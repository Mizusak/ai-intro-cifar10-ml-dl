"""路线 A：经典传统机器学习模型构建工厂。"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED


def build_gaussian_nb() -> GaussianNB:
    """高斯朴素贝叶斯：假设各维特征在给定类别下条件独立且服从高斯分布。"""
    return GaussianNB()


def build_decision_tree(max_depth=16, seed: int = SEED) -> DecisionTreeClassifier:
    """决策树：通过基尼指数递归划分特征空间，max_depth 控制过拟合风险。"""
    return DecisionTreeClassifier(criterion="gini", max_depth=max_depth, random_state=seed)


def build_knn(n_neighbors: int = 5) -> KNeighborsClassifier:
    """K 近邻：基于欧氏距离的非参数惰性学习分类器（距离加权可缓解边界噪声）。"""
    return KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance", n_jobs=-1)


def build_random_forest(n_estimators: int = 200, max_depth=24, seed: int = SEED) -> RandomForestClassifier:
    """随机森林：Bagging 集成多棵去相关决策树，显著降低单一树的方差。"""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1,
    )


def build_linear_svm(C: float = 0.01, seed: int = SEED) -> LinearSVC:
    """线性支持向量机：在大规模高维样本上通过坐标下降法寻找最大间隔超平面。"""
    return LinearSVC(C=C, max_iter=3000, random_state=seed)


def build_rbf_svm(C: float = 3.0, seed: int = SEED) -> SVC:
    """RBF 核支持向量机：通过高斯径向基核将特征隐式映射至高维空间以实现非线性划分。"""
    return SVC(kernel="rbf", C=C, gamma="scale", random_state=seed)
