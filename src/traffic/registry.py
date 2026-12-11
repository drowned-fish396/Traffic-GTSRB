"""A small name -> object registry, shared by models, optimizers and activations."""


class Registry:
    def __init__(self, kind):
        self.kind = kind
        self._items = {}

    def register(self, name):
        def decorator(obj):
            if name in self._items:
                raise ValueError(f"{self.kind} {name!r} is already registered")
            self._items[name] = obj
            return obj
        return decorator

    def get(self, name):
        if name not in self._items:
            raise ValueError(f"unknown {self.kind} {name!r}, available: {self.names()}")
        return self._items[name]

    def names(self):
        return sorted(self._items)

    def __contains__(self, name):
        return name in self._items

    def unregister(self, name):
        del self._items[name]
