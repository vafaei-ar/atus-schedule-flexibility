"""Estimate standardized unmet-leave rates with BLS replicate-weight intervals."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import build_design_matrices, dmatrices
from scipy.special import expit

from feasibility_counts import format_estimate, read_module


JOB_COLUMNS = ['TEIO1COW', 'TRDPFTPT', 'TRMJOCGR', 'TRCHILDNUM']
DETAILED_JOB_COLUMNS = ['TRMJOCC1', 'TRMJIND1']
ROSTER_COLUMNS = ['TEAGE', 'TESEX']
WAVE_YEARS = {'1718': (2017, 2018), '2425': (2024, 2025)}
GROUPS = list(product((0, 1), repeat=2))


def read_core_year(directory, year, file_type, columns):
    separator = '_' if year == 2017 else '-'
    archive_path = directory / f'atus{file_type}{separator}{year}.zip'
    with ZipFile(archive_path) as archive:
        data_file, = (name for name in archive.namelist() if name.lower().endswith('.dat'))
        with archive.open(data_file) as data:
            return pd.read_csv(data, usecols=lambda name: name.upper() in columns).rename(
                columns=str.upper
            )


def join_adult_covariates(data, directory, detailed_jobs=False, years=WAVE_YEARS['2425']):
    job_columns = JOB_COLUMNS + DETAILED_JOB_COLUMNS if detailed_jobs else JOB_COLUMNS
    job_files = [
        read_core_year(directory, year, 'resp', ['TUCASEID', *job_columns])
        for year in years
    ]
    roster_files = [
        read_core_year(directory, year, 'rost', ['TUCASEID', 'TULINENO', *ROSTER_COLUMNS])
        for year in years
    ]
    roster_keys = ['TUCASEID', 'TULINENO']
    # The roster includes household members. Retain the survey respondent only.
    roster = pd.concat(roster_files).loc[lambda frame: frame.TULINENO.eq(1)]
    data = data.merge(roster, on=roster_keys, how='left', validate='one_to_one')
    data = data.merge(pd.concat(job_files), on='TUCASEID', how='left', validate='one_to_one')
    if data[['TEAGE', *job_columns, 'TESEX']].isna().any().any():
        raise ValueError('Some leave respondents lack linked age, sex, or job information.')
    data = data.loc[data.TEAGE.ge(18)].copy()
    valid = (
        data.TESEX.isin([1, 2])
        & data.TEIO1COW.between(1, 5)
        & data.TRDPFTPT.isin([1, 2])
        & data.TRMJOCGR.between(1, 6)
        & data.TRCHILDNUM.ge(0)
    )
    if not valid.all():
        raise ValueError('Unexpected covariate codes in the adult sample.')
    if detailed_jobs and not (
        data.TRMJOCC1.between(1, 10) & data.TRMJIND1.between(1, 13)
    ).all():
        raise ValueError('Unexpected occupation or industry codes in the adult sample.')
    data['age_decades'] = (data.TEAGE - 45) / 10
    data['age_squared'] = data.age_decades ** 2
    data['government'] = data.TEIO1COW.isin([1, 2, 3]).astype(int)
    data['children'] = data.TRCHILDNUM.gt(0).astype(int)
    return data


def standardized_rates(data, outcome, terms, weights):
    response, observed = dmatrices(f'{outcome} ~ no_paid * no_flex{terms}', data)
    scenarios = [
        build_design_matrices(
            [observed.design_info], data.assign(no_paid=no_paid, no_flex=no_flex)
        )[0]
        for no_paid, no_flex in GROUPS
    ]
    rates = []
    for column in weights.T:
        # Scaling improves numerical conditioning without changing the estimates.
        model = sm.GLM(response, observed, family=sm.families.Binomial(),
                       freq_weights=column / column.mean())
        result = model.fit()
        if not result.converged:
            raise ValueError('Weighted logistic model did not converge.')
        rates.append([
            100 * np.average(expit(scenario @ result.params), weights=column)
            for scenario in scenarios
        ])
    return np.array(rates).T


def print_results(title, rates):
    print(title)
    for (no_paid, no_flex), estimates in zip(GROUPS, rates, strict=True):
        leave = 'No paid leave' if no_paid else 'Paid leave'
        schedule = 'no flexible hours' if no_flex else 'flexible hours'
        print(f'  {leave}, {schedule}: {format_estimate(estimates)}%')
    paid_gap = rates[1] - rates[0]
    unpaid_gap = rates[3] - rates[2]
    for label, estimates in (
        ('Schedule gap with paid leave', paid_gap),
        ('Schedule gap with no paid leave', unpaid_gap),
        ('Difference between schedule gaps', unpaid_gap - paid_gap),
    ):
        print(f'  {label}: {format_estimate(estimates)} percentage points')


def compare_health_leave(data, terms, weight_columns):
    # The reason-specific question is only asked of workers who receive paid leave.
    has_paid_leave = data.LUPAID.eq(1)
    answered = data.LEPDOIL.isin([1, 2])
    print(f'Unknown illness-specific access among workers with paid leave: '
          f'{(has_paid_leave & ~answered).sum():,}')
    sample = data.loc[~has_paid_leave | answered].copy()
    if not sample.loc[sample.any_unmet.eq(1), 'LRNL1OIL'].isin([1, 2]).all():
        raise ValueError('Missing own-health reason among workers with unmet leave.')
    sample['health_unmet'] = (sample.any_unmet.eq(1) & sample.LRNL1OIL.eq(1)).astype(int)
    no_health_leave = (sample.LUPAID.eq(2) | sample.LEPDOIL.eq(2)).astype(int)
    print(f'Common sample: {len(sample):,} adults. Reclassified as lacking illness-specific '
          f'paid leave: {sample.LEPDOIL.eq(2).sum():,}')
    print(sample.assign(no_paid=no_health_leave).groupby(['no_paid', 'no_flex']).agg(
        respondents=('TUCASEID', 'size'),
        any_unmet=('any_unmet', 'sum'),
        health_unmet=('health_unmet', 'sum'),
    ).to_string())
    weights = sample[weight_columns].to_numpy(dtype=float)
    for outcome, name in (
        ('any_unmet', 'Any unmet leave'),
        ('health_unmet', 'Unmet leave for own illness or medical care'),
    ):
        for label, model_data in (
            ('general paid leave', sample),
            ('paid leave for own illness or medical care', sample.assign(no_paid=no_health_leave)),
        ):
            print_results(f'{name}, grouped by access to {label}',
                          standardized_rates(model_data, outcome, terms, weights))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('data_directory', type=Path)
    parser.add_argument('--wave', choices=WAVE_YEARS, default='2425',
                        help='Leave module wave, default: 2024–2025.')
    model_args = parser.add_mutually_exclusive_group()
    model_args.add_argument('--shift-only', action='store_true',
                            help='Use the leave module alone for a preliminary shift adjustment.')
    model_args.add_argument('--job-detail', action='store_true',
                            help='Compare finer occupation and industry controls on the adult sample.')
    model_args.add_argument('--health-leave', action='store_true',
                            help='Compare general and illness-specific paid-leave access.')
    args = parser.parse_args()
    years = WAVE_YEARS[args.wave]
    respondents = read_module(args.data_directory, 'resp', args.wave)
    replicates = read_module(args.data_directory, 'wgts', args.wave)
    data = respondents.merge(replicates, on='TUCASEID', how='outer', validate='one_to_one',
                             indicator=True)
    if not data['_merge'].eq('both').all():
        raise ValueError('Respondent records and replicate weights do not match.')

    data = data.loc[data.LUPAID.isin([1, 2])].copy()
    if not data.LEJF_1.isin([1, 2]).all() or not data.LENOLV.isin([1, 2]).all():
        raise ValueError('Unexpected flexibility or unmet-leave codes.')
    data['no_paid'] = data.LUPAID.eq(2).astype(int)
    data['no_flex'] = data.LEJF_1.eq(2).astype(int)
    data['any_unmet'] = data.LENOLV.eq(1).astype(int)

    if args.shift_only:
        if not data.LRSCHEDULE.between(1, 7).all():
            raise ValueError('Unexpected shift codes.')
        data['non_daytime'] = data.LRSCHEDULE.ne(1).astype(int)
        terms = ' + non_daytime'
        title = 'Preliminary model adjusted for daytime versus other shift, ages 15 and up'
    else:
        data = join_adult_covariates(data, args.data_directory, detailed_jobs=args.job_detail,
                                     years=years)
        terms = (' + age_decades + age_squared + C(TESEX) + C(TRMJOCGR)'
                 ' + C(TRDPFTPT) + government + children')
        title = 'Adult model adjusted for worker and job characteristics'

    weight_columns = ['LUFINLWGT', *(f'LUFINLWGT{i:03d}' for i in range(1, 161))]
    print(f'ATUS Leave Module, {years[0]}–{years[1]}')
    if args.health_leave:
        compare_health_leave(data, terms, weight_columns)
        return
    weights = data[weight_columns].to_numpy(dtype=float)
    print(f'Analytic sample: {len(data):,} respondents, {data.any_unmet.sum():,} cases of unmet leave')
    print_results('Unadjusted on the same analytic sample',
                  standardized_rates(data, 'any_unmet', '', weights))
    print_results(title, standardized_rates(data, 'any_unmet', terms, weights))
    if args.job_detail:
        finer_occupation = terms.replace('C(TRMJOCGR)', 'C(TRMJOCC1)')
        print_results('Adult model with 10 occupation groups and 13 industry groups',
                      standardized_rates(data, 'any_unmet',
                                         finer_occupation + ' + C(TRMJIND1)', weights))


if __name__ == '__main__':
    main()
