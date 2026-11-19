"""Advisory task selection, never authorization to train."""
import csv
import io
import math
from pathlib import Path


def read_csv_preview(path):
    """Read a bounded CSV without silently repairing malformed records."""
    with Path(path).open('rb') as stream:
        raw = stream.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError('CSV exceeds 10 MiB.')
    text = raw.decode('utf-8-sig')
    if '\x00' in text:
        raise ValueError('CSV contains null characters.')
    reader = csv.reader(io.StringIO(text, newline=''), strict=True)
    names = next(reader, [])
    if not 2 <= len(names) <= 256 or any(not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError('Use unique, nonempty column names and at least two columns.')
    rows = []
    for row in reader:
        if len(row) != len(names) or len(rows) >= 100_000:
            raise ValueError('Malformed CSV row or row limit exceeded.')
        rows.append(row)
    if not rows:
        raise ValueError('CSV has no data rows.')
    return names, rows


def suggest_task(values):
    """Heuristics do not determine the semantic meaning of numeric labels.

    Only returns aggregate advice; no raw target values are returned.
    Eligibility and split checks remain the responsibility of each search.
    """
    values = [str(v).strip() if v is not None else '' for v in values]
    result = {'suggested_task': None, 'requires_confirmation': True,
              'row_count': len(values), 'unique_count': len(set(values)),
              'policy': 'target_advice_v1'}
    if not values or any(v.lower() in {'', 'nan', 'na', 'null', 'none', 'n/a'} for v in values):
        return result | {'blocked': True, 'reason': 'Target contains missing values.'}
    if len(set(values)) < 2:
        return result | {'blocked': True, 'reason': 'Target is constant.'}
    try:
        numbers = [float(v) for v in values]
    except ValueError:
        if len(set(values)) > max(20, len(values) // 2):
            return result | {'blocked': False, 'reason': 'Many distinct text labels: check whether this is an ID or free text.'}
        return result | {'blocked': False, 'suggested_task': 'classification',
                         'reason': 'Repeated text labels suggest categories.'}
    if not all(math.isfinite(n) for n in numbers):
        return result | {'blocked': True, 'reason': 'Target contains nonfinite numbers.'}
    unique = len(set(numbers))
    if unique < 2:
        return result | {'blocked': True, 'reason': 'Numeric target is constant.'}
    if unique <= 20 or all(n.is_integer() for n in numbers):
        return result | {'blocked': False, 'reason': 'Numeric values may be categories, counts or measurements. Choose their meaning.'}
    return result | {'blocked': False, 'suggested_task': 'regression',
                     'reason': 'Many distinct decimal values suggest a continuous measurement; confirm its meaning.'}


def infer_feature_types(names, rows, target_column):
    """Infer storage types only; numeric codes may still need semantic overrides.

    No feature is dropped. Leading-zero codes and common ID column names stay
    categorical. The UI exposes these defaults before fitting.
    """
    if target_column not in names:
        raise ValueError('Unknown target column.')
    numeric, categorical, notes = [], [], []
    for index, name in enumerate(names):
        if name == target_column:
            continue
        values = [row[index].strip() for row in rows if row[index].strip()]
        is_numeric = bool(values)
        if name.lower() == 'id' or name.lower().endswith('_id'):
            is_numeric = False
        for value in values:
            try:
                number = float(value)
            except ValueError:
                is_numeric = False
                continue
            if not math.isfinite(number):
                raise ValueError(f'Feature {name!r} contains a nonfinite number.')
            # Preserve codes such as 001; ordinary 0.1 is a measurement.
            unsigned = value.lstrip('+-')
            if len(unsigned) > 1 and unsigned.startswith('0') and unsigned[1].isdigit():
                is_numeric = False
        if is_numeric and len(set(values)) <= 10:
            notes.append(f'{name}: few distinct numbers; use --numeric-columns to override if these are class codes.')
        if name.lower() == 'id' or name.lower().endswith('_id'):
            notes.append(f'{name}: possible identifier retained as categorical; review its predictive meaning.')
        (numeric if is_numeric else categorical).append(name)
    return {'numeric_columns': numeric, 'categorical_columns': categorical, 'notes': notes}
