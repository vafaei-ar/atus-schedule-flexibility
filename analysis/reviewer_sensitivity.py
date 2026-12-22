"""Check job controls and describe reasons for unmet leave in both ATUS waves."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from adjusted_unmet_leave import WAVE_YEARS, join_adult_covariates, read_core_year, standardized_rates
from feasibility_counts import format_estimate, read_module

BASE_TERMS = (
    ' + age_decades + age_squared + C(TESEX) + C(TRMJOCGR)'
    ' + C(TRDPFTPT) + government + children'
)
REASONS = {
    'LRNL2TMW': 'Too much work',
    'LRNL2COV': 'No one available to cover shift',
    'LRNL2NEG': 'Concern about employment consequences',
    'LRNL2LD': 'Leave denied',
    'LRNL2MAA': 'Made alternate arrangements',
    'LRNL2SVL': 'Wanted to save leave',
    'LRNL2NEL': 'Did not have enough leave',
    'LRNL2AFF': 'Could not afford income loss',
}


def describe_reasons(data, weights):
    eligible = data.no_paid.eq(0)
    reasons = data.loc[eligible & data.any_unmet.eq(1), list(REASONS)]
    if not reasons.isin([1, 2]).all().all():
        raise ValueError('Unexpected missing or invalid reason among workers with unmet leave.')
    for no_flex in (0, 1):
        domain = eligible & data.no_flex.eq(no_flex)
        unmet = domain & data.any_unmet.eq(1)
        print(f'Paid leave, no_flex={no_flex}: {domain.sum()} workers, {unmet.sum()} with unmet leave')
        for field, label in REASONS.items():
            event = unmet & data[field].eq(1)
            conditional = 100 * weights[event].sum(axis=0) / weights[unmet].sum(axis=0)
            overall = 100 * weights[event].sum(axis=0) / weights[domain].sum(axis=0)
            print(f'  {label}: n={event.sum()}; conditional {format_estimate(conditional)}; '
                  f'overall {format_estimate(overall)}')


def report(data, terms, tag, weight_columns):
    rates = standardized_rates(data, 'any_unmet', terms, data[weight_columns].to_numpy())
    paid = rates[1] - rates[0]
    no_paid = rates[3] - rates[2]
    print(f'{tag}, n={len(data)}: paid gap {format_estimate(paid)}; '
          f'no paid gap {format_estimate(no_paid)}; difference {format_estimate(no_paid - paid)}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('data_directory', type=Path)
    parser.add_argument('--wave', choices=WAVE_YEARS, required=True)
    args = parser.parse_args()
    years = WAVE_YEARS[args.wave]
    data = read_module(args.data_directory, 'resp', args.wave)
    weights = read_module(args.data_directory, 'wgts', args.wave)
    data = data.merge(weights, on='TUCASEID', how='outer', validate='one_to_one', indicator=True)
    if not data._merge.eq('both').all():
        raise ValueError('Respondent and weight files do not match.')
    data = join_adult_covariates(data.loc[data.LUPAID.isin([1, 2])], args.data_directory, years=years)
    if not data.LEJF_1.isin([1, 2]).all() or not data.LENOLV.isin([1, 2]).all():
        raise ValueError('Unexpected flexibility or unmet-leave codes.')
    data = data.assign(no_paid=data.LUPAID.eq(2).astype(int),
                       no_flex=data.LEJF_1.eq(2).astype(int),
                       any_unmet=data.LENOLV.eq(1).astype(int))
    earnings = pd.concat([
        read_core_year(args.data_directory, year, 'resp', ['TUCASEID', 'TRERNWA'])
        for year in years
    ])
    data = data.merge(earnings, on='TUCASEID', how='left', validate='one_to_one')
    if data.TRERNWA.isna().any() or not data.LRSCHEDULE.between(1, 7).all():
        raise ValueError('Missing linked earnings or invalid usual schedule.')
    columns = ['LUFINLWGT', *(f'LUFINLWGT{i:03d}' for i in range(1, 161))]
    describe_reasons(data, data[columns].to_numpy())
    data['non_daytime'] = data.LRSCHEDULE.ne(1).astype(int)
    report(data, BASE_TERMS + ' + non_daytime', 'Usual shift added', columns)
    earn = data.loc[data.TRERNWA.gt(0)].copy()
    earn['earnings_quintile'] = pd.qcut(earn.TRERNWA, q=5)
    report(earn, BASE_TERMS, 'Original model, earnings sample', columns)
    report(earn, BASE_TERMS + ' + non_daytime', 'Usual shift added, earnings sample', columns)
    report(earn, BASE_TERMS + ' + non_daytime + C(earnings_quintile)',
           'Usual shift and earnings added, earnings sample', columns)


if __name__ == '__main__':
    main()
