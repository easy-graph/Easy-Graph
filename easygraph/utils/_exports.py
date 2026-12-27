def deferred_exports(namespace, modules, *, optional=()):
    """Keep helpers outside the graph construction path until first use."""
    from importlib import import_module

    package = namespace["__name__"]
    # Freeze the names inherited by the two legacy star importers.
    # Later imports of unrelated utility submodules stay in this package.
    legacy = set(namespace).union(modules)
    complete = False

    def publish():
        nonlocal complete
        if complete:
            return
        # Module imports already synchronize concurrent initializers. Do
        # not hold a second lock around imports or replace monkeypatches.
        for part in modules:
            module = import_module("." + part, package)
            names = getattr(module, "__all__", None)
            if names is None:
                names = [n for n in vars(module) if not n.startswith("_")]
            for name in names:
                legacy.add(name)
                namespace.setdefault(name, getattr(module, name))
        complete = True

    def resolve(name):
        if name in optional:
            module = import_module(name)
            namespace[name] = module
            return module
        if name == "__all__":
            publish()
            return [n for n in tuple(namespace) if not n.startswith("_")]
        if not name.startswith("_"):
            publish()
            if name in namespace:
                return namespace[name]
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def listing():
        publish()
        return sorted(namespace)

    def inherited(name):
        # The graph and path modules used to import all utility names.
        # Preserve explicit imports from those modules without eagerly
        # initializing the entire conversion and file-handling stack.
        if not name.startswith("_"):
            publish()
            if name in legacy and name in namespace:
                return namespace[name]
        raise AttributeError(name)

    return resolve, listing, inherited
