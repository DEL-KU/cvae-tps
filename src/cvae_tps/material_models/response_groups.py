"""The five database families used for donor selection."""

FAMILIES = {
    'F1': 'Ceramics and glasses',
    'F2': 'Metals and alloys',
    'F3': 'Polymers',
    'F4': 'Polymer-matrix composites',
    'F5': 'Carbon and graphite',
}


def family_members(sources, family_id):
    """No subfamily, composition, grade, direction, or source-based exclusions."""
    if family_id not in FAMILIES:
        raise ValueError(f'Unknown database family: {family_id}')
    return [key for key, record in sources.items() if record['family_id'] == family_id]
