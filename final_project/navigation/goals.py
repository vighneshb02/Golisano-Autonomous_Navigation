"""Goal points: a file with one "x y" per line (map frame, metres), or inline "x,y;x,y"."""
import os

from ament_index_python.packages import get_package_share_directory


def goal_file(spec):
    """Path of a goal file; a bare name is looked up in the package's goals folder."""
    if os.path.isfile(spec):
        return spec
    path = os.path.join(get_package_share_directory('final_project'), 'goals', spec)
    if os.path.isfile(path):
        return path
    raise FileNotFoundError(f'no goal file {spec} (here or in the package goals folder)')


def load_goals(spec):
    if not spec:
        return []
    if ',' in spec and not os.path.isfile(spec):
        return [tuple(float(v) for v in g.split(','))[:2] for g in spec.split(';') if g.strip()]
    goals = []
    with open(goal_file(spec)) as f:
        for line in f:
            v = line.split()
            if len(v) >= 2:
                goals.append((float(v[0]), float(v[1])))
    return goals
