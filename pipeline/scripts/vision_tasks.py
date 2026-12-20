"""Marigold prediction layouts. Names are local, pinned model directories."""


def traits(name):
    models={'marigold-iid-appearance-v1-1':('appearance',2),
            'marigold-iid-lighting-v1-1':('iid',3),
            'marigold-normals-v1-1':('normals',1)}
    if name not in models:
        raise ValueError('Unknown decomposition layout')
    return models[name]
