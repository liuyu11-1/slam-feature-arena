"""Registry for feature extractors and matchers with compatibility validation."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Type

from .base import BaseExtractor, BaseMatcher


# Accept older API calls without listing the misleading name in the UI.
_MATCHER_ALIASES = {"BF-L2 / MNN (Ratio Test)": "BF-L2 (Ratio Test)"}


class AlgorithmRegistry:
    """Central registry managing all available extractors and matchers."""

    def __init__(self) -> None:
        self._extractors: Dict[str, Type[BaseExtractor]] = {}
        self._matchers: Dict[str, Type[BaseMatcher]] = {}
        self._extractor_instances: Dict[str, BaseExtractor] = {}
        self._matcher_instances: Dict[str, BaseMatcher] = {}

    def register_extractor(self, cls: Type[BaseExtractor]) -> Type[BaseExtractor]:
        self._extractors[cls.name] = cls
        return cls

    def register_matcher(self, cls: Type[BaseMatcher]) -> Type[BaseMatcher]:
        self._matchers[cls.name] = cls
        return cls

    def list_extractors(self) -> List[str]:
        return list(self._extractors.keys())

    def list_matchers(self) -> List[str]:
        return list(self._matchers.keys())

    def get_extractor_cls(self, name: str) -> Type[BaseExtractor]:
        if name not in self._extractors:
            raise KeyError(f"Unknown extractor: {name}")
        return self._extractors[name]

    def get_matcher_cls(self, name: str) -> Type[BaseMatcher]:
        name = _MATCHER_ALIASES.get(name, name)
        if name not in self._matchers:
            raise KeyError(f"Unknown matcher: {name}")
        return self._matchers[name]

    def get_extractor(self, name: str) -> BaseExtractor:
        if name not in self._extractor_instances:
            self._extractor_instances[name] = self.get_extractor_cls(name)()
        return self._extractor_instances[name]

    def get_matcher(self, name: str) -> BaseMatcher:
        cls = self.get_matcher_cls(name)
        if cls.name not in self._matcher_instances:
            self._matcher_instances[cls.name] = cls()
        return self._matcher_instances[cls.name]

    def get_compatible_matchers(self, extractor_name: str) -> List[str]:
        """Return all matchers compatible with the given extractor."""
        ext_cls = self.get_extractor_cls(extractor_name)
        desc_type = ext_cls.descriptor_type
        compatible: List[str] = []
        for m_name, m_cls in self._matchers.items():
            if m_cls.is_end_to_end:
                compatible.append(m_name)
            elif "*" in m_cls.supported_descriptor_types or desc_type in m_cls.supported_descriptor_types:
                compatible.append(m_name)
        return compatible

    def check_compatibility(self, extractor_name: str, matcher_name: str) -> Tuple[bool, str]:
        """Check whether an extractor + matcher pair can be executed together."""
        matcher_name = _MATCHER_ALIASES.get(matcher_name, matcher_name)
        if extractor_name not in self._extractors:
            return False, f"未知的特征提取算法: {extractor_name}"
        if matcher_name not in self._matchers:
            return False, f"未知的特征匹配算法: {matcher_name}"

        ext_cls = self._extractors[extractor_name]
        mat_cls = self._matchers[matcher_name]

        if mat_cls.is_end_to_end:
            return True, "端到端无检测器匹配模式（将直接对两张图像进行联合特征提取与匹配）"

        if "*" in mat_cls.supported_descriptor_types or ext_cls.descriptor_type in mat_cls.supported_descriptor_types:
            return True, "兼容"

        supported = ", ".join(mat_cls.supported_descriptor_types)
        return (
            False,
            f"组合不兼容：`{extractor_name}` 输出特征类型为 `{ext_cls.descriptor_type}`，"
            f"而 `{matcher_name}` 仅支持 `{supported}`。",
        )


REGISTRY = AlgorithmRegistry()
