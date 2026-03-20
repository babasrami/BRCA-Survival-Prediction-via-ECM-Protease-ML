from __future__ import annotations

import argparse

from breast_cancer_ecm_survival.pipeline import Config, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Run the breast cancer ECM protease survival analysis pipeline.'
    )
    parser.add_argument('--data', default='Data.xlsx', help='Path to the Excel input dataset.')
    parser.add_argument('--base-dir', default='results_survival_pipeline', help='Directory for intermediate outputs.')
    parser.add_argument('--output-dir', default='Results', help='Directory for manuscript-ready outputs.')
    parser.add_argument('--random-state', type=int, default=1000, help='Random seed.')
    parser.add_argument('--test-size', type=float, default=0.30, help='Held-out test fraction.')
    parser.add_argument('--cv-folds', type=int, default=5, help='Number of cross-validation folds.')
    parser.add_argument('--min-subtype-n', type=int, default=30, help='Minimum subtype size for subtype-specific analysis.')
    parser.add_argument('--top-n-features', type=int, default=15, help='Top ranked proteases to include in multivariable models.')
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = Config(
        data_path=args.data,
        base_dir=args.base_dir,
        output_dir=args.output_dir,
        random_state=args.random_state,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        min_subtype_n=args.min_subtype_n,
        top_n_features=args.top_n_features,
    )
    report = run_pipeline(config)
    print('Pipeline complete.')
    print(f"Outputs: {report['output_dir']}")


if __name__ == '__main__':
    main()
