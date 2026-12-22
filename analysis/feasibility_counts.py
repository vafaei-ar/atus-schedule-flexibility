"""Check outcome counts and precision using the two public 2024–2025 BLS leave ZIPs."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def read_module(data_directory, file_type, wave='2425'):
    with ZipFile(data_directory / f'lv{file_type}-{wave}.zip') as archive:
        with archive.open(f'lv{file_type}_{wave}.dat') as data:
            frame = pd.read_csv(data)
    return frame.rename(columns=str.upper)


def weighted_rates(weights, outcome, group):
    return 100 * weights[group & outcome].sum(axis=0) / weights[group].sum(axis=0)


def format_estimate(estimates):
    point, *replicates = estimates
    # BLS ATUS User's Guide, section 7.5, uses 4/160 times the sum of squared deviations.
    standard_error = np.sqrt(4 * np.mean(np.square(np.asarray(replicates) - point)))
    return f'{point:.2f} ({point - 1.96 * standard_error:.2f}, {point + 1.96 * standard_error:.2f})'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('data_directory', type=Path)
    arguments = parser.parse_args()
    respondents = read_module(arguments.data_directory, 'resp')
    replicates = read_module(arguments.data_directory, 'wgts')
    data = respondents.merge(replicates, on='TUCASEID', validate='one_to_one', how='outer',
                             indicator=True)
    if not data['_merge'].eq('both').all():
        raise ValueError('Respondent records and replicate weights do not match.')
    weight_columns = ['LUFINLWGT', *(f'LUFINLWGT{i:03d}' for i in range(1, 161))]
    weights = data[weight_columns].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights[:, 0] == 0).any():
        raise ValueError('Invalid survey weights.')

    paid_leave = data.LUPAID
    flexible_hours = data.LEJF_1
    if not data.LENOLV.isin([1, 2]).all() or not flexible_hours.isin([1, 2]).all():
        raise ValueError('Unexpected missing outcome or schedule status.')
    any_unmet = data.LENOLV.eq(1).to_numpy()
    # The reason item is structurally inapplicable for workers without unmet leave.
    if not data.loc[any_unmet, 'LRNL1OIL'].isin([1, 2]).all():
        raise ValueError('Missing own-health reason among workers with unmet leave.')
    health_unmet = any_unmet & data.LRNL1OIL.eq(1).to_numpy()
    outcomes = {'Any unmet leave': any_unmet, 'Own illness or medical care': health_unmet}

    print(f'Matched respondents: {len(data):,}')
    print(f'Unknown paid-leave access: {(~paid_leave.isin([1, 2])).sum():,}')
    print(f'BLS checks — paid leave: {np.average(paid_leave.eq(1), weights=weights[:, 0]):.1%}, '
          f'flexible hours: {np.average(flexible_hours.eq(1), weights=weights[:, 0]):.1%}, '
          f'any unmet leave: {np.average(any_unmet, weights=weights[:, 0]):.1%}, '
          f'own health among workers with unmet leave: '
          f'{np.average(health_unmet[any_unmet], weights=weights[any_unmet, 0]):.1%}')
    print('Groups | Respondents | Any unmet n, weighted % (95% CI) | Health unmet n, weighted % (95% CI)')
    estimates = {}
    for paid in (1, 2):
        for flexible in (1, 2):
            group = (paid_leave.eq(paid) & flexible_hours.eq(flexible)).to_numpy()
            row = [f'{"Paid" if paid == 1 else "No paid"} leave, '
                   f'{"flexible hours" if flexible == 1 else "no flexible hours"}',
                   f'{group.sum():,}']
            for name, outcome in outcomes.items():
                rates = weighted_rates(weights, outcome, group)
                estimates[name, paid, flexible] = rates
                row.append(f'{outcome[group].sum():,}; {format_estimate(rates)}')
            print(' | '.join(row))
    for name in outcomes:
        for paid, label in ((1, 'paid leave'), (2, 'no paid leave')):
            schedule_gap = estimates[name, paid, 2] - estimates[name, paid, 1]
            print(f'{name}: schedule gap with {label}, percentage points (95% CI): '
                  f'{format_estimate(schedule_gap)}')
        fixed_hours_gap = estimates[name, 2, 2] - estimates[name, 1, 2]
        flexible_hours_gap = estimates[name, 2, 1] - estimates[name, 1, 1]
        print(f'{name}: paid-leave gap with fixed hours minus gap with flexible hours, '
              f'percentage points (95% CI): {format_estimate(fixed_hours_gap - flexible_hours_gap)}')


if __name__ == '__main__':
    main()
