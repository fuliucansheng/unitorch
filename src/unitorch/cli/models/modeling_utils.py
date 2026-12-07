# Copyright (c) FULIUCANSHENG.
# Licensed under the MIT License.

import abc
from dataclasses import dataclass, fields
from itertools import chain
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch
import torch.distributed as dist


def _merge_object_batches(values: List[Any]) -> Any:
    if values[0] is None:
        return None
    if all(isinstance(value, list) for value in values):
        return list(chain.from_iterable(values))
    return values


def _assert_matching_keys(
    items: Sequence[Any],
    attr: str,
    error_message: Optional[str] = None,
) -> List[str]:
    keys = list(getattr(items[0], attr).keys())
    for item in items[1:]:
        if list(getattr(item, attr).keys()) != keys:
            if error_message is not None:
                raise ValueError(error_message)
            raise AssertionError(
                f"Mismatched keys for {attr}: {list(getattr(item, attr).keys())} != {keys}"
            )
    return keys


def _update_attrs(obj: Any, store: Dict[str, Any], updated: Dict[str, Any]) -> None:
    store.update(updated)
    for key, value in updated.items():
        setattr(obj, key, value)


def _transform_tensor_dict(
    tensors: Dict[str, Optional[torch.Tensor]],
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> Dict[str, Optional[torch.Tensor]]:
    return {
        key: (fn(value) if value is not None else None)
        for key, value in tensors.items()
    }


def _transform_list_tensor_dict(
    list_tensors: Dict[str, Optional[List[torch.Tensor]]],
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> Dict[str, Optional[List[torch.Tensor]]]:
    return {
        key: (
            [fn(tensor) for tensor in value]
            if value is not None and len(value) > 0 and value[0] is not None
            else (list(value) if value is not None else None)
        )
        for key, value in list_tensors.items()
    }


def _sync_tensor_dict(
    tensors: Dict[str, Optional[torch.Tensor]],
    dim: int = 0,
) -> Dict[str, Optional[torch.Tensor]]:
    updated: Dict[str, Optional[torch.Tensor]] = {}
    world_size = dist.get_world_size()
    for key, value in tensors.items():
        if value is not None:
            buckets = [value.clone() for _ in range(world_size)]
            dist.all_gather(buckets, value)
            updated[key] = torch.cat(buckets, dim=dim)
        else:
            updated[key] = None
    return updated


def _sync_list_tensor_dict(
    list_tensors: Dict[str, Optional[List[torch.Tensor]]],
) -> Dict[str, Optional[List[torch.Tensor]]]:
    updated: Dict[str, Optional[List[torch.Tensor]]] = {}
    world_size = dist.get_world_size()
    for key, value in list_tensors.items():
        if value is not None:
            buckets: List[List[torch.Tensor]] = [[] for _ in range(world_size)]
            dist.all_gather_object(buckets, value)
            updated[key] = list(chain.from_iterable(buckets))
        else:
            updated[key] = None
    return updated


def _sync_object_dict(objects: Dict[str, Any]) -> Dict[str, Any]:
    updated: Dict[str, Any] = {}
    world_size = dist.get_world_size()
    for key, value in objects.items():
        if value is not None:
            buckets = [None for _ in range(world_size)]
            dist.all_gather_object(buckets, value)
            updated[key] = _merge_object_batches(buckets)
        else:
            updated[key] = None
    return updated


class TensorBatchMixin:
    """Holds a flat dict of tensors with collective batch operations."""

    def __init__(self, tensors: Optional[Dict] = None, **kwargs):
        self.__tensors__: Dict = {}
        for k, v in {**(tensors or {}), **kwargs}.items():
            if not hasattr(self, k):
                setattr(self, k, v)
            self.__tensors__[k] = v
        self.__post_init__()

    def __post_init__(self):
        if not hasattr(self, "__tensors__"):
            self.__tensors__ = {}
        for key, tensor in self.__tensors__.items():
            assert isinstance(tensor, torch.Tensor)
            setattr(self, key, tensor)

    @classmethod
    def union(cls, *items, dim: int = 0):
        if not items:
            return cls()
        keys = _assert_matching_keys(items, "__tensors__")
        merged = {
            key: (
                torch.cat([item.__tensors__[key] for item in items], dim=dim)
                if items[0].__tensors__[key] is not None
                else None
            )
            for key in keys
        }
        return cls(**merged)

    @classmethod
    def stack(cls, *items, dim: int = 0):
        if not items:
            return cls()
        keys = _assert_matching_keys(items, "__tensors__")
        merged = {
            key: (
                torch.stack([item.__tensors__[key] for item in items], dim=dim)
                if items[0].__tensors__[key] is not None
                else None
            )
            for key in keys
        }
        return cls(**merged)

    def add(self, tensors: Union[Dict, "TensorBatchMixin"]):
        src = tensors if isinstance(tensors, dict) else tensors.__tensors__
        for key, value in src.items():
            assert isinstance(value, torch.Tensor)
            if key in self.__tensors__:
                raise ValueError(f"{key!r} already exists in tensors.")
            self.__tensors__[key] = value
            setattr(self, key, value)

    def cpu(self, inplace: bool = False):
        updated = _transform_tensor_dict(self.__tensors__, lambda v: v.cpu())
        if inplace:
            _update_attrs(self, self.__tensors__, updated)
            return None
        return type(self)(**updated)

    def cuda(self, inplace: bool = False):
        updated = _transform_tensor_dict(self.__tensors__, lambda v: v.cuda())
        if inplace:
            _update_attrs(self, self.__tensors__, updated)
            return None
        return type(self)(**updated)

    def sync(self, dim: int = 0, inplace: bool = False):
        updated = _sync_tensor_dict(self.__tensors__, dim=dim)
        if inplace:
            _update_attrs(self, self.__tensors__, updated)
            return None
        return type(self)(**updated)

    def dict(self) -> Dict:
        return self.__tensors__


class TensorSeqMixin:
    """Holds a flat dict of tensor *lists* (variable-length sequences per sample)."""

    def __init__(self, list_tensors: Optional[Dict] = None, **kwargs):
        self.__list_tensors__: Dict = {}
        for k, v in {**(list_tensors or {}), **kwargs}.items():
            if not hasattr(self, k):
                setattr(self, k, v)
            self.__list_tensors__[k] = v
        self.__post_init__()

    def __post_init__(self):
        if not hasattr(self, "__list_tensors__"):
            self.__list_tensors__ = {}
        normalised = {}
        for key, value in self.__list_tensors__.items():
            if isinstance(value, torch.Tensor):
                value = [value]
            normalised[key] = value
        self.__list_tensors__ = normalised
        for key, lst in self.__list_tensors__.items():
            assert isinstance(lst, list) and all(
                isinstance(t, torch.Tensor) for t in lst
            )
            setattr(self, key, lst)

    @classmethod
    def union(cls, *items, dim: int = 0):
        if not items:
            return cls()
        keys = _assert_matching_keys(items, "__list_tensors__")
        merged = {
            key: (
                list(chain.from_iterable(item.__list_tensors__[key] for item in items))
                if items[0].__list_tensors__[key] is not None
                else None
            )
            for key in keys
        }
        return cls(**merged)

    @classmethod
    def stack(cls, *items, dim: int = 0):
        if not items:
            return cls()
        keys = _assert_matching_keys(items, "__list_tensors__")
        merged = {}
        for key in keys:
            parts = [item.__list_tensors__[key] for item in items]
            if parts[0] is not None:
                assert all(len(p) == 1 for p in parts)
                merged[key] = list(chain.from_iterable(parts))
            else:
                merged[key] = None
        return cls(**merged)

    def add(self, list_tensors: Union[Dict, "TensorSeqMixin"]):
        src = (
            list_tensors
            if isinstance(list_tensors, dict)
            else list_tensors.__list_tensors__
        )
        for key, value in src.items():
            if key in self.__list_tensors__:
                raise ValueError(f"{key!r} already exists in list tensors.")
            if isinstance(value, torch.Tensor):
                value = [value]
            self.__list_tensors__[key] = value
            setattr(self, key, value)

    def cpu(self, inplace: bool = False):
        updated = _transform_list_tensor_dict(self.__list_tensors__, lambda v: v.cpu())
        if inplace:
            _update_attrs(self, self.__list_tensors__, updated)
            return None
        return type(self)(**updated)

    def cuda(self, inplace: bool = False):
        updated = _transform_list_tensor_dict(self.__list_tensors__, lambda v: v.cuda())
        if inplace:
            _update_attrs(self, self.__list_tensors__, updated)
            return None
        return type(self)(**updated)

    def sync(self, inplace: bool = False):
        updated = _sync_list_tensor_dict(self.__list_tensors__)
        if inplace:
            _update_attrs(self, self.__list_tensors__, updated)
            return None
        return type(self)(**updated)

    def dict(self) -> Dict:
        return self.__list_tensors__


class ObjectBatchMixin:
    """Holds a flat dict of arbitrary Python objects."""

    def __init__(self, objects: Optional[Dict] = None, **kwargs):
        self.__objects__: Dict = {}
        for k, v in {**(objects or {}), **kwargs}.items():
            if not hasattr(self, k):
                setattr(self, k, v)
            self.__objects__[k] = v
        self.__post_init__()

    def __post_init__(self):
        if not hasattr(self, "__objects__"):
            self.__objects__ = {}
        for key, value in self.__objects__.items():
            setattr(self, key, value)

    @classmethod
    def union(cls, *items, dim: int = 0):
        if not items:
            return cls()
        keys = _assert_matching_keys(items, "__objects__")
        merged = {
            key: _merge_object_batches([item.__objects__[key] for item in items])
            for key in keys
        }
        return cls(**merged)

    @classmethod
    def stack(cls, *items, dim: int = 0):
        if not items:
            return cls()
        keys = _assert_matching_keys(items, "__objects__")
        merged = {
            key: (
                [item.__objects__[key] for item in items]
                if items[0].__objects__[key] is not None
                else None
            )
            for key in keys
        }
        return cls(**merged)

    def add(self, objects: Union[Dict, "ObjectBatchMixin"]):
        src = objects if isinstance(objects, dict) else objects.__objects__
        for key, value in src.items():
            if key in self.__objects__:
                raise ValueError(f"{key!r} already exists in objects.")
            self.__objects__[key] = value
            setattr(self, key, value)

    def cpu(self, inplace: bool = False):
        if inplace:
            return None
        return type(self)(**self.__objects__)

    def cuda(self, inplace: bool = False):
        if inplace:
            return None
        return type(self)(**self.__objects__)

    def sync(self, inplace: bool = False):
        updated = _sync_object_dict(self.__objects__)
        if inplace:
            _update_attrs(self, self.__objects__, updated)
            return None
        return type(self)(**updated)

    def dict(self) -> Dict:
        return self.__objects__


class TensorMixMixin(TensorBatchMixin, TensorSeqMixin, ObjectBatchMixin):
    """Combines tensor, tensor-sequence, and object batch dictionaries."""

    def __init__(
        self,
        dict_of_tensors: Optional[Dict[str, torch.Tensor]] = None,
        dict_of_list_tensors: Optional[Dict[str, List[torch.Tensor]]] = None,
        dict_of_objects: Optional[Dict[str, Any]] = None,
    ):
        self.__tensors__ = dict_of_tensors or {}
        self.__list_tensors__ = dict_of_list_tensors or {}
        self.__objects__ = dict_of_objects or {}
        self.__post_init__()

    def __post_init__(self):
        TensorBatchMixin.__post_init__(self)
        TensorSeqMixin.__post_init__(self)
        ObjectBatchMixin.__post_init__(self)

    @classmethod
    def union(cls, *items, dim: int = 0):
        if not items:
            return cls()
        t_keys = _assert_matching_keys(
            items, "__tensors__", "Tensor key mismatch in union."
        )
        l_keys = _assert_matching_keys(
            items, "__list_tensors__", "List-tensor key mismatch in union."
        )
        o_keys = _assert_matching_keys(
            items, "__objects__", "Object key mismatch in union."
        )
        new_t = {
            k: (
                torch.cat([i.__tensors__[k] for i in items], dim=dim)
                if items[0].__tensors__[k] is not None
                else None
            )
            for k in t_keys
        }
        new_l = {
            k: (
                list(chain.from_iterable(i.__list_tensors__[k] for i in items))
                if items[0].__list_tensors__[k] is not None
                else None
            )
            for k in l_keys
        }
        new_o = {
            k: _merge_object_batches([i.__objects__[k] for i in items])
            for k in o_keys
        }
        return cls(
            dict_of_tensors=new_t,
            dict_of_list_tensors=new_l,
            dict_of_objects=new_o,
        )

    @classmethod
    def stack(cls, *items, dim: int = 0):
        if not items:
            return cls()
        t_keys = _assert_matching_keys(
            items, "__tensors__", "Tensor key mismatch in stack."
        )
        l_keys = _assert_matching_keys(
            items, "__list_tensors__", "List-tensor key mismatch in stack."
        )
        o_keys = _assert_matching_keys(
            items, "__objects__", "Object key mismatch in stack."
        )
        new_t = {
            k: (
                torch.stack([i.__tensors__[k] for i in items], dim=dim)
                if items[0].__tensors__[k] is not None
                else None
            )
            for k in t_keys
        }
        new_l = {
            k: (
                [i.__list_tensors__[k] for i in items]
                if items[0].__list_tensors__[k] is not None
                else None
            )
            for k in l_keys
        }
        new_o = {
            k: (
                [i.__objects__[k] for i in items]
                if items[0].__objects__[k] is not None
                else None
            )
            for k in o_keys
        }
        return cls(
            dict_of_tensors=new_t,
            dict_of_list_tensors=new_l,
            dict_of_objects=new_o,
        )

    def add(self, other: Union[TensorBatchMixin, TensorSeqMixin, ObjectBatchMixin]):
        if isinstance(other, TensorBatchMixin):
            TensorBatchMixin.add(self, other.__tensors__)
        if isinstance(other, TensorSeqMixin):
            TensorSeqMixin.add(self, other.__list_tensors__)
        if isinstance(other, ObjectBatchMixin):
            ObjectBatchMixin.add(self, other.__objects__)

    def cpu(self, inplace: bool = False):
        new_t = _transform_tensor_dict(self.__tensors__, lambda v: v.cpu())
        new_l = _transform_list_tensor_dict(self.__list_tensors__, lambda v: v.cpu())
        new_o = dict(self.__objects__)
        if inplace:
            _update_attrs(self, self.__tensors__, new_t)
            _update_attrs(self, self.__list_tensors__, new_l)
            return None
        return type(self)(
            dict_of_tensors=new_t,
            dict_of_list_tensors=new_l,
            dict_of_objects=new_o,
        )

    def cuda(self, inplace: bool = False):
        new_t = _transform_tensor_dict(self.__tensors__, lambda v: v.cuda())
        new_l = _transform_list_tensor_dict(self.__list_tensors__, lambda v: v.cuda())
        new_o = dict(self.__objects__)
        if inplace:
            _update_attrs(self, self.__tensors__, new_t)
            _update_attrs(self, self.__list_tensors__, new_l)
            return None
        return type(self)(
            dict_of_tensors=new_t,
            dict_of_list_tensors=new_l,
            dict_of_objects=new_o,
        )

    def sync(self, dim: int = 0, inplace: bool = False):
        new_t = _sync_tensor_dict(self.__tensors__, dim=dim)
        new_l = _sync_list_tensor_dict(self.__list_tensors__)
        new_o = _sync_object_dict(self.__objects__)
        if inplace:
            _update_attrs(self, self.__tensors__, new_t)
            _update_attrs(self, self.__list_tensors__, new_l)
            _update_attrs(self, self.__objects__, new_o)
            return None
        return type(self)(
            dict_of_tensors=new_t,
            dict_of_list_tensors=new_l,
            dict_of_objects=new_o,
        )

    def dict(self) -> Dict:
        return {**self.__tensors__, **self.__list_tensors__, **self.__objects__}


# ---------------------------------------------------------------------------
# Abstract base markers
# ---------------------------------------------------------------------------


class ModelInputs(abc.ABC):
    pass


class ModelOutputs(abc.ABC):
    pass


class ModelTargets(abc.ABC):
    pass


# ---------------------------------------------------------------------------
# Concrete Input / Output / Target types
# ---------------------------------------------------------------------------


@dataclass(init=False)
class TensorInputs(ModelInputs, TensorBatchMixin):
    def __init__(self, inputs: Optional[Dict] = None, **kwargs):
        TensorBatchMixin.__init__(self, tensors=inputs, **kwargs)


@dataclass
class TensorOutputs(ModelOutputs, TensorBatchMixin):
    def __post_init__(self):
        self.__tensors__ = {f.name: getattr(self, f.name) for f in fields(self)}
        TensorBatchMixin.__post_init__(self)


@dataclass
class TensorTargets(ModelTargets, TensorBatchMixin):
    def __post_init__(self):
        self.__tensors__ = {f.name: getattr(self, f.name) for f in fields(self)}
        TensorBatchMixin.__post_init__(self)


@dataclass(init=False)
class ObjectInputs(ModelInputs, ObjectBatchMixin):
    def __init__(self, inputs: Optional[Dict] = None, **kwargs):
        ObjectBatchMixin.__init__(self, objects=inputs, **kwargs)


@dataclass
class ObjectOutputs(ModelOutputs, ObjectBatchMixin):
    def __post_init__(self):
        self.__objects__ = {f.name: getattr(self, f.name) for f in fields(self)}
        ObjectBatchMixin.__post_init__(self)


@dataclass
class ObjectTargets(ModelTargets, ObjectBatchMixin):
    def __post_init__(self):
        self.__objects__ = {f.name: getattr(self, f.name) for f in fields(self)}
        ObjectBatchMixin.__post_init__(self)


@dataclass(init=False)
class TensorSeqInputs(ModelInputs, TensorSeqMixin):
    def __init__(self, inputs: Optional[Dict] = None, **kwargs):
        TensorSeqMixin.__init__(self, list_tensors=inputs, **kwargs)


@dataclass
class TensorSeqOutputs(ModelOutputs, TensorSeqMixin):
    def __post_init__(self):
        self.__list_tensors__ = {f.name: getattr(self, f.name) for f in fields(self)}
        TensorSeqMixin.__post_init__(self)


@dataclass
class TensorSeqTargets(ModelTargets, TensorSeqMixin):
    def __post_init__(self):
        self.__list_tensors__ = {f.name: getattr(self, f.name) for f in fields(self)}
        TensorSeqMixin.__post_init__(self)


class TensorMixInputs(ModelInputs, TensorMixMixin):
    def __init__(
        self,
        dict_of_tensors: Optional[Dict[str, torch.Tensor]] = None,
        dict_of_list_tensors: Optional[Dict[str, List[torch.Tensor]]] = None,
        dict_of_objects: Optional[Dict[str, Any]] = None,
    ):
        TensorMixMixin.__init__(
            self,
            dict_of_tensors=dict_of_tensors,
            dict_of_list_tensors=dict_of_list_tensors,
            dict_of_objects=dict_of_objects,
        )


class TensorMixOutputs(ModelOutputs, TensorMixMixin):
    def __init__(
        self,
        dict_of_tensors: Optional[Dict[str, torch.Tensor]] = None,
        dict_of_list_tensors: Optional[Dict[str, List[torch.Tensor]]] = None,
        dict_of_objects: Optional[Dict[str, Any]] = None,
    ):
        TensorMixMixin.__init__(
            self,
            dict_of_tensors=dict_of_tensors,
            dict_of_list_tensors=dict_of_list_tensors,
            dict_of_objects=dict_of_objects,
        )


class TensorMixTargets(ModelTargets, TensorMixMixin):
    def __init__(
        self,
        dict_of_tensors: Optional[Dict[str, torch.Tensor]] = None,
        dict_of_list_tensors: Optional[Dict[str, List[torch.Tensor]]] = None,
        dict_of_objects: Optional[Dict[str, Any]] = None,
    ):
        TensorMixMixin.__init__(
            self,
            dict_of_tensors=dict_of_tensors,
            dict_of_list_tensors=dict_of_list_tensors,
            dict_of_objects=dict_of_objects,
        )


@dataclass
class LossOutputs(TensorOutputs):
    loss: torch.Tensor
