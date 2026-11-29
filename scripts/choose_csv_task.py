"""Select a prediction target; EvoMind supplies task, typing and metric defaults."""
import argparse
from backend.ml.selection_metrics import METRICS, LABELS, resolve_metric, metric_direction
from backend.data.task_suggestion import read_csv_preview, suggest_task, infer_feature_types


def ask_task():
    while True:
        value = input('Classification or Regression? (or cancel): ').strip().lower()
        if value in {'classification', 'regression', 'cancel'}:
            return value
        print('Please enter Classification or Regression.')


def main(argv=None, *, search_runner=None, workflow=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--max-evaluations', type=int, default=12)
    parser.add_argument('--metric', choices=['f1_macro', 'accuracy', 'rmse', 'mae', 'r2'])
    parser.add_argument('--task', choices=['classification', 'regression'], help='Override task suggestion.')
    parser.add_argument('--numeric-columns', nargs='*', default=None,
                        help='Advanced: override automatic feature typing; omitted means automatic.')
    parser.add_argument('--strategy', choices=['mutation_only', 'random', 'llm_guided'], default='mutation_only')
    parser.add_argument('--provider', choices=['ollama', 'openai', 'anthropic'], default='ollama')
    parser.add_argument('--model')
    parser.add_argument('--max-llm-calls', type=int, default=1)
    parser.add_argument('--call-timeout', type=float, default=60)
    parser.add_argument('--max-output-tokens', type=int)
    parser.add_argument('--checkpoint', help='Regression checkpoint file.')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--pause-after', type=int, help='Pause regression after additional fit attempts.')
    args = parser.parse_args(argv)
    if not 2 <= args.max_evaluations <= 1000:
        parser.error('Fit budget must be between 2 and 1000.')
    try:
        names, rows = read_csv_preview(args.csv)
        print('Which column do you want to predict?')
        for i, name in enumerate(names, 1):
            print(f'{i}: {name}')
        while True:
            value = input('Target column number or exact name (or cancel): ').strip()
            if value.lower() == 'cancel':
                print('Cancelled. No training started.')
                return None
            if value in names:
                target = value
                break
            if value.isdigit() and 1 <= int(value) <= len(names):
                target = names[int(value) - 1]
                break
            print('Choose a column number or exact name from the list.')
        advice = suggest_task([row[names.index(target)] for row in rows])
        if advice['blocked']:
            raise ValueError(advice['reason'])
        task = args.task or advice['suggested_task']
        if task is None:
            print(advice['reason'])
            task = ask_task()
        if task == 'cancel':
            print('Cancelled. No training started.')
            return None
        if args.numeric_columns is None:
            typing = infer_feature_types(names, rows, target)
            numeric = typing['numeric_columns']
            for note in typing['notes']:
                print('Review:', note)
        else:
            numeric = args.numeric_columns
            if len(set(numeric)) != len(numeric) or any(n not in names or n == target for n in numeric):
                raise ValueError('Numeric feature names must be unique, known, and exclude the target.')
        selected_metric = resolve_metric(task, args.metric)
        while True:
            direction = 'lower' if metric_direction(selected_metric) == 'minimize' else 'higher'
            metric = f'{LABELS[selected_metric]} ({direction} is better)'
            print(f'\nTarget: {target} | Task: {task.title()} | Optimize: {metric}')
            print('Numeric features:', ', '.join(numeric) or '(none)')
            print('Categorical features:', ', '.join(n for n in names if n != target and n not in numeric) or '(none)')
            print(f'Search: {args.strategy}; at most {args.max_evaluations} fits. Task/type defaults are suggestions.')
            if workflow:
                workflow_task = 'regression' if workflow is True else workflow
                print(f'Workflow: {workflow_task} search, one reserved-test evaluation, then model export.')
            action = input('Press Enter to start; type metric or task to change, or cancel to stop: ').strip().lower()
            if action == 'metric':
                choices = METRICS[task]
                print('Metrics:', ', '.join(choices), '| Recommended:', choices[0])
                while True:
                    value = input('Metric name (Enter = recommended; cancel = keep current): ').strip().lower()
                    if value == 'cancel':
                        break
                    if not value or value in choices:
                        selected_metric = value or choices[0]
                        break
                    print('Choose one of:', ', '.join(choices))
                continue
            if action == 'task':
                task = ask_task()
                if task != 'cancel':
                    selected_metric = resolve_metric(task)
                    continue
            if action in {'classification', 'regression'}:
                task = action
                selected_metric = resolve_metric(task)
                continue
            if action not in {'', 'run', 'start'}:
                print('Cancelled. No training started.')
                return None
            break
    except (EOFError, KeyboardInterrupt):
        print('\nCancelled. No training started.')
        return None
    except (ValueError, OSError) as exc:
        print(f'Cannot start: {exc}')
        return None
    workflow_task = 'regression' if workflow is True else workflow
    if workflow and task != workflow_task:
        raise ValueError(f'This workflow requires {workflow_task.title()}. '
                         'Use the matching workflow command for the other task.')
    from scripts.demo_csv_search import main as run_search
    if search_runner is not None:
        run_search = search_runner
    options = ['--task', task, '--csv', args.csv, '--target', target,
               '--metric', selected_metric, '--strategy', args.strategy, '--max-evaluations', str(args.max_evaluations),
               '--numeric-columns', *numeric]
    if args.checkpoint or args.resume or args.pause_after is not None:
        if task != 'regression':
            print('These checkpoint options currently require Regression.')
            return None
        if args.checkpoint:
            options += ['--checkpoint', args.checkpoint]
        if args.resume:
            options += ['--resume']
        if args.pause_after is not None:
            options += ['--pause-after', str(args.pause_after)]
    if args.strategy == 'llm_guided':
        options += ['--provider', args.provider, '--model', args.model or ('qwen2.5:3b' if args.provider == 'ollama' else ''),
                    '--max-llm-calls', str(args.max_llm_calls), '--call-timeout', str(args.call_timeout)]
        if task == 'classification':
            options += ['--llm-scheduling', 'after_measured_feedback', '--llm-feedback-format', 'compact']
        if args.max_output_tokens is not None:
            options += ['--max-output-tokens', str(args.max_output_tokens)]
    try:
        return run_search(options)
    except ValueError as exc:
        if workflow:
            raise
        print(f'Search could not proceed: {exc}')
        print('Review the selected target and input data before retrying.')
        return None



if __name__ == '__main__':
    main()
