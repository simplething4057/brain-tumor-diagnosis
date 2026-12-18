"""
Meta-Classifier: feature vector → {GLI, MEN, MET} 분류
백엔드 지원:
  - type: "random_forest"  — scikit-learn RandomForest (기본값, 빠른 프로토타입)
  - type: "mlp"            — PyTorch 3층 MLP (비선형 특징 조합, 더 높은 표현력)
  - type: "cnn"            — T1c 패치 End-to-End 3D CNN (세그멘테이션 불필요)
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from loguru import logger


LABEL_MAP = {"GLI": 0, "MEN": 1, "MET": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
CLASSES = ["GLI", "MEN", "MET"]


class _TorchMLP:
    """
    PyTorch 3층 MLP 래퍼.
    sklearn RF와 동일한 fit / predict / predict_proba 인터페이스를 제공한다.

    구조: n_features → 128 → 64 → 32 → 3
    정규화: Dropout(0.3) + BatchNorm1d
    옵티마이저: Adam, lr=1e-3, weight_decay=1e-4
    손실함수: CrossEntropyLoss (class_weight balanced 지원)
    """

    def __init__(self, n_features: int = 21, epochs: int = 300, lr: float = 1e-3,
                 dropout: float = 0.3, batch_size: int = 32):
        self.n_features = n_features
        self.epochs = epochs
        self.lr = lr
        self.dropout = dropout
        self.batch_size = batch_size
        self._net = None
        self._scaler = None

    def _build_net(self):
        import torch.nn as nn
        n = self.n_features
        return nn.Sequential(
            nn.Linear(n, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 3),
        )

    def _require_torch(self):
        try:
            import torch  # noqa: F401
        except (ImportError, OSError) as e:
            raise RuntimeError(
                "PyTorch MLP를 사용하려면 torch가 설치되어 있어야 합니다.\n"
                "Docker(Linux) 환경에서는 정상 동작합니다.\n"
                f"원인: {e}"
            ) from e

    def fit(self, X: np.ndarray, y: np.ndarray, class_weight: str = "balanced"):
        self._require_torch()
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import StandardScaler

        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(X).astype(np.float32)

        # 클래스 가중치 계산
        weights = None
        if class_weight == "balanced":
            counts = np.bincount(y, minlength=3).astype(float)
            counts = np.where(counts == 0, 1, counts)
            weights = torch.tensor(1.0 / counts / (1.0 / counts).sum() * 3, dtype=torch.float32)

        self._net = self._build_net()
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        X_t = torch.tensor(X)
        y_t = torch.tensor(y, dtype=torch.long)

        self._net.train()
        for epoch in range(self.epochs):
            idx = np.random.permutation(len(X_t))
            for start in range(0, len(idx), self.batch_size):
                batch_idx = idx[start:start + self.batch_size]
                xb, yb = X_t[batch_idx], y_t[batch_idx]
                optimizer.zero_grad()
                criterion(self._net(xb), yb).backward()
                optimizer.step()
            scheduler.step()

        self._net.eval()
        logger.info(f"MLP 학습 완료 ({self.epochs} epochs)")

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._require_torch()
        import torch
        X = self._scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            logits = self._net(torch.tensor(X))
            return logits.argmax(dim=1).numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._require_torch()
        import torch
        import torch.nn.functional as F
        X = self._scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            logits = self._net(torch.tensor(X))
            return F.softmax(logits, dim=1).numpy()


class TumorTypeClassifier:
    """
    GLI / MEN / MET 3종 분류기.

    config["classifier"]["type"]:
        "random_forest"  — scikit-learn RF (기본값)
        "mlp"            — PyTorch MLP (더 높은 표현력)
        "cnn"            — T1c 패치 End-to-End 3D CNN (세그멘테이션 불필요)
    """

    def __init__(self, config: dict):
        clf_cfg = config["classifier"]
        self.model_type = clf_cfg.get("type", "random_forest")
        self.save_path = Path(clf_cfg["model_save_path"])

        if self.model_type == "cnn":
            from src.classifier.cnn3d_classifier import _TorchCNN3D  # noqa: E402
            cnn_cfg = clf_cfg.get("cnn", {})
            self.model = _TorchCNN3D(
                epochs=cnn_cfg.get("epochs", 50),
                lr=cnn_cfg.get("lr", 1e-3),
                dropout=cnn_cfg.get("dropout", 0.5),
                batch_size=cnn_cfg.get("batch_size", 4),
            )
        elif self.model_type == "mlp":
            mlp_cfg = clf_cfg.get("mlp", {})
            self.model = _TorchMLP(
                epochs=mlp_cfg.get("epochs", 300),
                lr=mlp_cfg.get("lr", 1e-3),
                dropout=mlp_cfg.get("dropout", 0.3),
                batch_size=mlp_cfg.get("batch_size", 32),
            )
        else:
            rf_cfg = clf_cfg.get("random_forest", {})
            self.model = RandomForestClassifier(
                n_estimators=rf_cfg.get("n_estimators", 200),
                max_depth=rf_cfg.get("max_depth", 10),
                class_weight=rf_cfg.get("class_weight", "balanced"),
                random_state=42,
                n_jobs=-1,
            )
        self.feature_names: list[str] = []
        self.is_fitted = False

    def fit(self, X, y: list[str]) -> None:
        """
        Args:
            X: feature DataFrame  — RF / MLP 모드
               또는 np.ndarray [N,1,H,W,D] — CNN 모드
            y: 레이블 리스트 ["GLI", "MEN", "MET", ...]
        """
        y_enc = np.array([LABEL_MAP[label] for label in y])
        logger.info(f"분류기 학습 시작 ({self.model_type}): {len(y_enc)}개 샘플")

        if self.model_type == "cnn":
            # X는 [N, 1, H, W, D] numpy array
            self.feature_names = []
            self.model.fit(X, y_enc)
        elif self.model_type == "mlp":
            self.feature_names = list(X.columns)
            self.model.n_features = X.shape[1]
            self.model.fit(X.values, y_enc)
        else:
            self.feature_names = list(X.columns)
            self.model.fit(X.values, y_enc)

        self.is_fitted = True
        logger.info("학습 완료")

    def predict(self, X) -> list[str]:
        if not self.is_fitted:
            raise RuntimeError("모델이 학습되지 않았습니다. fit() 먼저 실행.")
        if self.model_type == "cnn":
            y_pred = self.model.predict(X)
        else:
            y_pred = self.model.predict(X[self.feature_names].values)
        return [INV_LABEL_MAP[int(y)] for y in y_pred]

    def predict_proba(self, X) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("모델이 학습되지 않았습니다.")
        if self.model_type == "cnn":
            proba = self.model.predict_proba(X)
        else:
            proba = self.model.predict_proba(X[self.feature_names].values)
        return pd.DataFrame(proba, columns=CLASSES)

    def evaluate(self, X: pd.DataFrame, y_true: list[str]) -> dict:
        y_pred = self.predict(X)
        report = classification_report(y_true, y_pred, output_dict=True)
        cm = confusion_matrix(y_true, y_pred, labels=["GLI", "MEN", "MET"])

        logger.info("\n" + classification_report(y_true, y_pred))
        logger.info(f"Confusion Matrix:\n{cm}")

        return {"report": report, "confusion_matrix": cm.tolist()}

    def feature_importance(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("모델이 학습되지 않았습니다.")
        imp = self.model.feature_importances_
        return (
            pd.DataFrame({"feature": self.feature_names, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self) -> None:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.save_path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"모델 저장: {self.save_path}")

    @classmethod
    def load(cls, path: str | Path) -> "TumorTypeClassifier":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"모델 로드: {path}")
        return obj
