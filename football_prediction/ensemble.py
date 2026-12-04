from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import has_fit_parameter
from xgboost import XGBClassifier

BASE_MODEL_NAMES = ("naive_bayes", "svm", "xgboost", "mlp_classifier")

ENSEMBLE_NAMES = ("voting_hard", "voting_soft", "stacking")


class BalancedPipeline(ClassifierMixin, BaseEstimator):
    def __init__(self, pipeline: Pipeline, use_sample_weight: bool = True):
        self.pipeline = pipeline
        self.use_sample_weight = use_sample_weight

    def fit(self, X, y):
        pipeline = clone(self.pipeline)
        classifier = pipeline.named_steps["classifier"]

        self.target_encoder_ = None
        y_fit = y
        if isinstance(classifier, XGBClassifier):
            self.target_encoder_ = LabelEncoder()
            y_fit = self.target_encoder_.fit_transform(y)
            n_classes = len(self.target_encoder_.classes_)
            if n_classes == 2:
                classifier.set_params(
                    objective="binary:logistic", eval_metric="logloss"
                )
            else:
                classifier.set_params(
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    num_class=n_classes,
                )

        fit_params = {}
        if self.use_sample_weight and has_fit_parameter(classifier, "sample_weight"):
            fit_params["classifier__sample_weight"] = compute_sample_weight(
                "balanced", y
            )

        pipeline.fit(X, y_fit, **fit_params)

        self.pipeline_ = pipeline
        self.classes_ = (
            self.target_encoder_.classes_
            if self.target_encoder_ is not None
            else pipeline.classes_
        )
        return self

    def predict(self, X):
        predictions = self.pipeline_.predict(X)
        if self.target_encoder_ is None:
            return predictions
        return self.target_encoder_.inverse_transform(predictions.astype(int))

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)


def build_base_estimators(
    include_draws: bool,
    random_state: int,
    numeric_features: list[str],
    categorical_features: list[str],
    use_sample_weight: bool = True,
) -> list[tuple[str, BalancedPipeline]]:
    from .models import build_preprocessor, get_classifier, needs_scaling

    estimators = []
    for name in BASE_MODEL_NAMES:
        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        numeric_features,
                        categorical_features,
                        scale_numeric_features=needs_scaling(name),
                    ),
                ),
                ("classifier", get_classifier(name, include_draws, random_state)),
            ]
        )
        estimators.append((name, BalancedPipeline(pipeline, use_sample_weight)))

    return estimators


def build_ensemble(
    ensemble_name: str,
    include_draws: bool,
    random_state: int,
    numeric_features: list[str],
    categorical_features: list[str],
    use_sample_weight: bool = True,
    n_splits: int = 5,
):
    estimators = build_base_estimators(
        include_draws,
        random_state,
        numeric_features,
        categorical_features,
        use_sample_weight,
    )

    if ensemble_name == "voting_hard":
        return VotingClassifier(estimators=estimators, voting="hard", n_jobs=1)

    if ensemble_name == "voting_soft":
        return VotingClassifier(estimators=estimators, voting="soft", n_jobs=1)

    if ensemble_name == "stacking":
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=random_state,
            ),
            stack_method="predict_proba",
            cv=RepeatedStratifiedKFold(
                n_splits=n_splits, n_repeats=1, random_state=random_state
            ),
            passthrough=False,
            n_jobs=1,
        )

    raise ValueError(f"Ensemble desconhecido: {ensemble_name}")
