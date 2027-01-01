"""Run on the original competition zip. Prints aggregate statistics only."""
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import RepeatedStratifiedKFold


def concordance(time, event, risk):
    # For equal times, only an event paired with a censored observation counts.
    pairs = event[:, None] & ((time[:, None] < time) |
                             ((time[:, None] == time) & ~event))
    i, j = np.where(pairs)
    return ((risk[i] > risk[j]).sum() + .5 * (risk[i] == risk[j]).sum()) / len(i)


def features(archive, split, cutoff=99):
    def read(name):
        with archive.open(name + '.csv') as f:
            return pd.read_csv(f, index_col='USUBJID')

    main = read(split)
    assert main.index.is_unique
    raw = main.drop(columns=['STUDYTYPE', 'PROGRESS', 'PROGRESSDAY'], errors='ignore')
    core = raw.loc[:, ~raw.columns.str.contains('_')].copy()
    core['sites'] = core.filter(regex='^METALOC').sum(axis=1, min_count=1)
    core['HISTGRAD'] = core.HISTGRAD.replace(99, np.nan)
    core = pd.get_dummies(core, columns=['ETHNIC', 'AEACNRIB'], dummy_na=True, dtype=float)
    detail = raw.filter(regex='_').copy()
    for prefix in ['SAE', 'CTC', 'MH']:
        cols = detail.columns[detail.columns.str.startswith(prefix)]
        empty = raw[prefix + 'COUNT'].eq(0)
        detail.loc[empty, cols] = detail.loc[empty, cols].fillna(0)
        if split == 'train' and cutoff == 99:
            print(prefix, 'positive total but no breakdown:',
                  (raw[prefix + 'COUNT'].gt(0) & detail[cols].isna().all(axis=1)).sum())

    blocks = dict(raw=raw, core=core, detail=detail)
    prior = pd.DataFrame(index=main.index)
    visits = pd.DataFrame(index=main.index)
    for name, day in [('PriorMED', 'PTMEDSTARTDAY'), ('PriorSUR', 'SURGERYDAY'),
                      ('PriorRAD', 'RADIOSTARTDAY'), ('ECOG', 'ECOGDAY'),
                      ('QS1', 'QSDAY'), ('QS2', 'QSDAY'), ('VS', 'VSTESTDAY'), ('ECG', 'ECGDAY')]:
        table = read(split + '/' + name)
        assert table.index.isin(main.index).all()
        assert not table.filter(regex='DAY$').gt(99).any().any()
        if name.startswith('Prior'):
            past = table[table[day] < 0].groupby(level=0)
            prior[name + '_days'] = past[day].nunique().reindex(main.index, fill_value=0)
            prior[name + '_recency'] = -past[day].max()
            if name == 'PriorMED':
                prior['classes'] = past.PTMEDNAM.nunique()
                prior['settings'] = past.PTMEDSET.nunique()
                prior['reason_progression'] = past.PTMEDREAS.min().map({1: 1, 2: 0})
            continue
        table = table[table[day] <= cutoff].drop(columns=['QRSINTERV', 'PRINTERV'], errors='ignore')
        daily = table.groupby(['USUBJID', day]).median().reset_index(level=day)
        visits[name + '_n'] = daily.groupby(level=0).size().reindex(main.index, fill_value=0)
        visits[name + '_last'] = daily.groupby(level=0)[day].max()

        def window(start, end):
            return daily[daily[day].between(start, end)].drop(columns=day).groupby(level=0).median()

        early, late = window(-45, 14), window(56, 99)
        change = late - early
        blocks[name] = pd.concat([early.add_suffix('_base'), late.add_suffix('_late'),
                                  change.add_suffix('_delta')], axis=1)
        if split == 'train' and cutoff == 99:
            print(name, 'early / late / paired:', len(early), len(late), change.notna().any(axis=1).sum())
    blocks.update(prior=prior, visits=visits, med=prior.drop(columns=prior.filter(regex='^Prior(SUR|RAD)').columns),
                  dates=prior.filter(regex='^Prior'))
    return main, {k: v.reindex(main.index) for k, v in blocks.items()}


def run(path):
    with ZipFile(path) as archive:
        main, blocks = features(archive, 'train')
        _, stress = features(archive, 'train', 63)
        test, demo = features(archive, 'test')
    assert all(len(x) == len(test) for x in demo.values())
    time = main.PROGRESSDAY.to_numpy()
    event = main.PROGRESS.to_numpy(bool)
    assert time.min() > 99 and main.STUDYTYPE.eq(2).all()
    print('patients, events, constant inputs:', len(main), event.sum(), (blocks['raw'].nunique() <= 1).sum())
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(main, event))
    print('columns | mean C (original, truncated visits) | original C per repeat')
    compact = 'core prior ECOG QS1 QS2'
    for spec in ['raw', 'core', 'core detail', 'core prior', 'core ECOG', 'core QS1 QS2',
                 'core med', 'core dates', 'core prior ECOG', 'core prior QS1 QS2',
                 'core prior VS', 'core prior ECG', 'core prior visits',
                 compact, compact + ' VS', compact + ' ECG', compact + ' visits',
                 compact + ' detail VS ECG visits']:
        x, masked = [pd.concat([b[k] for k in spec.split()], axis=1) for b in (blocks, stress)]
        assert x.columns.equals(masked.columns) and x.columns.is_unique
        scores = []
        for train, val in folds:
            model = CatBoostRegressor(loss_function='Cox', iterations=100, depth=4, learning_rate=.05,
                                      random_seed=42, verbose=False, allow_writing_files=False, thread_count=4)
            model.fit(x.iloc[train], np.where(event, time, -time)[train])
            scores.append([concordance(time[val], event[val], model.predict(data.iloc[val]))
                           for data in (x, masked)])
        scores = np.array(scores)
        print(spec, x.shape[1], scores.mean(axis=0).round(5), scores[:, 0].reshape(5, 5).mean(1).round(4))


if __name__ == '__main__':
    assert concordance(np.array([1, 1, 2]), np.array([True, False, True]), np.array([2, 1, 2])) == .75
    run(sys.argv[1])
