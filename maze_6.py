# maze_5.py
# Requirements:
#   pip install pygame numpy
# And have AIMA-Python on your PYTHONPATH:

"""
Maze generator + visualizer, plus a unified planner framework.

Search families:
- Uninformed (known-goal): DFS, BFS, UCS
- Informed  (known-goal): Greedy Best-First, A*, Weighted A*
- Unknown-goal explorers: same planners but target *any* frontier cell on an
  optimistic map (unknown tiles treated as free) until the Finish 'X' is seen,
  then replan to X on the true map.

Baselines: 'blind' (randomish) and 'view' (local greedy).

Energy model:
- Each move costs 1 (performance decremented).
- Reaching X stops the run.
- If energy hits 0 before X, add a distance-based penalty (BFS distance to X if
  reachable; otherwise a large fallback using Manhattan + area).
"""

import os, sys
parent_dir = os.path.dirname(os.getcwd())
sys.path.append(parent_dir)

from utils4e import *          # noqa: F401,F403 (kept for AIMA parity)
from agents import *            # XYEnvironment, Thing, Agent, Wall, etc.
from search import *

from collections import deque
import argparse
import base64
import json
import os
import random
import re
import numpy as np
import pygame
import logging
import math
import time
from numpy.random import randint
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

#-------------------- Logging --------------------

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

# -------------------- Things --------------------
class Food(Thing):  pass
class Water(Thing): pass
class Soil(Thing):  pass
class Finish(Thing):  pass  # the goal tile

# ---------- Direction helpers ----------
DIRS = {
    (0, -1): "move up",
    (0,  1): "move down",
    (-1, 0): "move left",
    (1,  0): "move right",
}
ACTIONS = {
    "move up":    (0, -1),
    "move down":  (0,  1),
    "move left":  (-1, 0),
    "move right": (1,  0),
}

def action_from_to(a, b):
    ax, ay = a; bx, by = b
    dx, dy = (bx - ax, by - ay)
    return DIRS.get((dx, dy), None)

# =====================================================================
#                      SEARCH PROBLEMS ALGORITHM
# =====================================================================

# --- Single-goal problem (known goal X) ---
class MazeGoalProblem(Problem):
    def __init__(self, start, goal, env, step_cost=lambda a,b: 1):
        super().__init__(initial=start, goal=goal)
        self.env = env
        self.goal = goal
        self.step_cost_fn = step_cost

    def actions(self, state):
        # neighbors are coordinates; we return neighbors as "actions"
        return [nb for nb in self.env.neighbors(state) if self.env.passable(nb)]

    def result(self, state, action):
        return action

    def goal_test(self, state):
        return state == self.goal

    def path_cost(self, c, s1, a, s2):
        return c + self.step_cost_fn(s1, s2)


def _path_or_none(node):
    return [n.state for n in node.path()] if node else None


def dfs_shortest_path(env, start, goal):
    return _path_or_none(depth_first_graph_search(MazeGoalProblem(start, goal, env)))


def bfs_shortest_path(env, start, goal):
    return _path_or_none(breadth_first_graph_search(MazeGoalProblem(start, goal, env)))


def ucs_shortest_path(env, start, goal):
    return _path_or_none(uniform_cost_search(MazeGoalProblem(start, goal, env)))


def greedy_shortest_path(env, start, goal):
    h = lambda n: MazePark.manhattan(n.state, goal)
    return _path_or_none(greedy_best_first_graph_search(MazeGoalProblem(start, goal, env), h))


def astar_shortest_path(env, start, goal):
    h = lambda n: MazePark.manhattan(n.state, goal)
    return _path_or_none(astar_search(MazeGoalProblem(start, goal, env), h))


def wastar_shortest_path(env, start, goal, w=1.5):
    # Weighted A*: f = g + w*h implemented by scaling the heuristic.
    h = lambda n: w * MazePark.manhattan(n.state, goal)
    return _path_or_none(astar_search(MazeGoalProblem(start, goal, env), h))


# --- Multi-goal problem (unknown goal; reach any frontier) ---
class FrontierProblem(Problem):
    """Reach any cell in `goals`. Supports custom passability/neighbor fns."""
    def __init__(self, start, goals, env, step_cost=lambda a,b: 1,
                 passable_fn=None, neighbors_fn=None):
        super().__init__(initial=start, goal=None)  # multi-goal
        self.goals = set(goals)
        self.env = env
        self.step_cost_fn = step_cost
        self.passable_fn = passable_fn or (lambda p: env.passable(p))
        # neighbors_fn returns a list of neighbor coords (not filtered)
        self.neighbors_fn = neighbors_fn or (lambda s: [nb for nb in env.neighbors(s)])

    def actions(self, state):
        return [nb for nb in self.neighbors_fn(state) if self.passable_fn(nb)]

    def result(self, state, action):
        return action

    def goal_test(self, state):
        return state in self.goals

    def path_cost(self, c, s1, a, s2):
        return c + self.step_cost_fn(s1, s2)


def dfs_to_any(start, goals, env, **kw):
    return _path_or_none(depth_first_graph_search(FrontierProblem(start, goals, env, **kw)))


def bfs_to_any(start, goals, env, **kw):
    return _path_or_none(breadth_first_graph_search(FrontierProblem(start, goals, env, **kw)))


def ucs_to_any(start, goals, env, **kw):
    return _path_or_none(uniform_cost_search(FrontierProblem(start, goals, env, **kw)))


def greedy_to_any(start, goals, env, h_single, **kw):
    h = lambda n: min(h_single(n.state, g) for g in goals)
    return _path_or_none(greedy_best_first_graph_search(FrontierProblem(start, goals, env, **kw), h))


def astar_to_any(start, goals, env, h_single, **kw):
    h = lambda n: min(h_single(n.state, g) for g in goals)
    return _path_or_none(astar_search(FrontierProblem(start, goals, env, **kw), h))


def wastar_to_any(start, goals, env, h_single, w=1.5, **kw):
    h = lambda n: w * min(h_single(n.state, g) for g in goals)
    return _path_or_none(astar_search(FrontierProblem(start, goals, env, **kw), h))


# =====================================================================
#                                AGENTS
# =====================================================================

# -------------------- Common policy helpers --------------------
def maybe_poo_or_bark(agent, move_candidates, bark_prob=0):
    """
    Poo at most once every `poo_every` moves (not turns).
    """
    if agent.poo_every and agent.steps >= getattr(agent, "_next_poo_at", agent.poo_every):
        agent._next_poo_at = agent.steps + agent.poo_every  # schedule the next poo
        return "poo"
    if move_candidates and random.random() < bark_prob:
        return "bark"
    return None


def update_knowledge_from_percepts(agent, percepts, env):
    """For memory-based agents: store what we see and remember Finish when seen."""
    for (x, y), kinds in percepts.items():
        agent.known[(x, y)] = set(kinds)
        if 'Wall' in kinds:
            agent.walls.add((x, y))
        else:
            agent.free.add((x, y))
        if 'Finish' in kinds and agent.finish_seen is None:
            agent.finish_seen = (x, y)


# -------------------- Agent bases --------------------
class DogBase(Agent):
    """Uniform base: energy=performance, steps, visited, poo cadence, decide()."""
    def __init__(self, program=None, energy=100):
        super().__init__(program)
        self.performance = energy
        self.energy_init = energy
        self.location = (0, 0)
        self.steps = 0
        self.visited = set()
        self.poo_every = 5
        self._next_poo_at = self.poo_every
        self.barks = 0
        self.stuck = False

    def __repr__(self): return f"<{type(self).__name__} at {self.location}>"

    def move(self, dx, dy):
        x, y = self.location
        self.location = (x + dx, y + dy)
        self.steps += 1
        self.visited.add(self.location)

    # Actions used by MazePark.execute_action()
    def eat(self, thing):   return isinstance(thing, Food)
    def drink(self, thing): return isinstance(thing, Water)
    def bark(self): #if the dog can't reach the gold barking
        self.barks += 1
        logger.debug(f"{type(self).__name__}: WOOF at {self.location}")
    def poo(self):  logger.debug(f"{type(self).__name__}: 💩 at {self.location}")

    def decide(self, percepts, env):
        if self.program:
            return self.program(percepts, env, self)
        raise NotImplementedError("Provide a program or override decide()")


class MemoryMixin:
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.known = {}
        self.walls = set()
        self.free  = set()
        self.finish_seen = None

    def update_memory(self, percepts, env):
        update_knowledge_from_percepts(self, percepts, env)


class PlannerMixin:
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._plan = []

    @staticmethod
    def path_to_actions(path):
        if not path or len(path) < 2: return []
        actions, prev = [], path[0]
        step_map = {(0,-1):"move up",(0,1):"move down",(-1,0):"move left",(1,0):"move right"}
        for cur in path[1:]:
            dx, dy = cur[0]-prev[0], cur[1]-prev[1]
            if (dx, dy) == (0, 0):
                prev = cur; continue
            mv = step_map.get((dx, dy))
            if mv is None: return []
            actions.append(mv)
            prev = cur
        return actions


# -------------------- Simple baselines --------------------
class BlindDog(DogBase): pass
class BigViewDog(DogBase): pass


def blind_dog_program_2d(percepts, env, agent: BlindDog):
    """Eat/drink on tile, poo every N moves, else random move with 10% bark."""
    here = percepts.get(agent.location, set())
    if 'Finish' in here: return "NoOp"
    if 'Food'   in here: return "eat"
    if 'Water'  in here: return "drink"

    x, y = agent.location
    moves = [name for name,(dx,dy) in ACTIONS.items() if env.passable((x+dx, y+dy))]
    mb = maybe_poo_or_bark(agent, moves, bark_prob=0)
    if mb: return mb
    return random.choice(moves) if moves else "bark"


def view_dog_program_2d(percepts, env, agent: BigViewDog):
    """Radius-1 greedy with memory of visited cells + poo/bark cadence."""
    here = percepts.get(agent.location, set())
    if 'Finish' in here: return "NoOp"
    if 'Food'   in here: return "eat"
    if 'Water'  in here: return "drink"

    x, y = agent.location
    neighbors = [(name, (x+dx, y+dy)) for name,(dx,dy) in ACTIONS.items() if env.passable((x+dx, y+dy))]
    # collectibles or finish adjacent
    for act, loc in neighbors:
        kinds = percepts.get(loc, set())
        if 'Food' in kinds or 'Water' in kinds or 'Finish' in kinds:
            return act

    mb = maybe_poo_or_bark(agent, [a for a,_ in neighbors], bark_prob=0)
    if mb: return mb

    unvisited = [act for act, loc in neighbors if loc not in agent.visited]
    if unvisited:
        return random.choice(unvisited)
    return random.choice([a for a,_ in neighbors]) if neighbors else "bark"


# -------------------- Known-goal planner dog --------------------
class PlannerDog(PlannerMixin, DogBase):
    def __init__(self, planner="bfs", *a, **k):
        super().__init__(*a, **k)
        self.planner = planner


def planner_program(percepts, env, agent: PlannerDog):
    here = percepts.get(agent.location, set())
    if 'Finish' in here: return "NoOp"

    if not agent._plan:
        start, goal = agent.location, env.finish
        if   agent.planner == "dfs":    path = dfs_shortest_path(env, start, goal)
        elif agent.planner == "bfs":    path = bfs_shortest_path(env, start, goal)
        elif agent.planner == "ucs":    path = ucs_shortest_path(env, start, goal)
        elif agent.planner == "greedy": path = greedy_shortest_path(env, start, goal)
        elif agent.planner == "astar":  path = astar_shortest_path(env, start, goal)
        elif agent.planner == "wastar": path = wastar_shortest_path(env, start, goal, w=1.5)
        else:                           path = None
        agent._plan = agent.path_to_actions(path)

    x, y = agent.location
    candidates = [name for name,(dx,dy) in ACTIONS.items() if env.passable((x+dx, y+dy))]
    mb = maybe_poo_or_bark(agent, candidates, bark_prob=0)
    if mb: return mb

    if agent._plan:
        nxt = agent._plan[0]
        dx, dy = ACTIONS[nxt]
        if not env.passable((x+dx, y+dy)):
            agent._plan.clear()
            return "bark"
        return agent._plan.pop(0)

    return "bark"


# -------------------- Unknown-goal explorer dog --------------------
class UnknownPlannerDog(MemoryMixin, PlannerMixin, DogBase):
    def __init__(self, planner="bfs", *a, **k):
        super().__init__(*a, **k)
        self.planner = planner


def unknown_planner_program(percepts, env, agent: UnknownPlannerDog):
    # Update memory
    agent.update_memory(percepts, env)

    here = percepts.get(agent.location, set())
    if 'Finish' in here: return "NoOp"
    if 'Food'   in here: return "eat"
    if 'Water'  in here: return "drink"

    x, y = agent.location
    move_candidates = [name for name,(dx,dy) in ACTIONS.items() if env.passable((x+dx, y+dy))]
    mb = maybe_poo_or_bark(agent, move_candidates, bark_prob=0)
    if mb: return mb

    # If we've seen the finish anywhere, plan to it on the true map
    if agent.finish_seen:
        if not agent._plan:
            start, goal = agent.location, agent.finish_seen
            if   agent.planner == "dfs":    path = dfs_shortest_path(env, start, goal)
            elif agent.planner == "bfs":    path = bfs_shortest_path(env, start, goal)
            elif agent.planner == "ucs":    path = ucs_shortest_path(env, start, goal)
            elif agent.planner == "greedy": path = greedy_shortest_path(env, start, goal)
            elif agent.planner == "astar":  path = astar_shortest_path(env, start, goal)
            elif agent.planner == "wastar": path = wastar_shortest_path(env, start, goal, w=1.5)
            else:                           path = None
            agent._plan = agent.path_to_actions(path)

        if agent._plan:
            nxt = agent._plan[0]
            dx, dy = ACTIONS[nxt]
            if not env.passable((x+dx, y+dy)):
                agent._plan.clear()
                return "bark"
            return agent._plan.pop(0)
        return "bark"

    # Otherwise, explore via frontier search on an optimistic map (unknown is free)
    def n4(p):
        px, py = p
        return [(px,py-1),(px,py+1),(px-1,py),(px+1,py)]

    frontier = {p for p in agent.free if any(nb not in agent.known for nb in n4(p))}
    if not frontier:
        unv = [name for name,(dx,dy) in ACTIONS.items()
               if env.passable((x+dx,y+dy)) and (x+dx,y+dy) not in agent.visited]
        if unv: return random.choice(unv)
        return random.choice(move_candidates) if move_candidates else "bark"

    if not agent._plan:
        # Optimistic map: unknown is free; only known walls + bounds block
        optimistic_passable = lambda p: env.is_inbounds(p) and (p not in agent.walls)
        neighbors4 = lambda s: n4(s)
        start = agent.location

        if   agent.planner == "dfs":
            path = dfs_to_any(start, frontier, env,
                              passable_fn=optimistic_passable, neighbors_fn=neighbors4)
        elif agent.planner == "bfs":
            path = bfs_to_any(start, frontier, env,
                              passable_fn=optimistic_passable, neighbors_fn=neighbors4)
        elif agent.planner == "ucs":
            path = ucs_to_any(start, frontier, env,
                              passable_fn=optimistic_passable, neighbors_fn=neighbors4)
        elif agent.planner == "greedy":
            path = greedy_to_any(start, frontier, env, MazePark.manhattan,
                                 passable_fn=optimistic_passable, neighbors_fn=neighbors4)
        elif agent.planner == "astar":
            path = astar_to_any(start, frontier, env, MazePark.manhattan,
                                passable_fn=optimistic_passable, neighbors_fn=neighbors4)
        elif agent.planner == "wastar":
            path = wastar_to_any(start, frontier, env, MazePark.manhattan, w=1.5,
                                 passable_fn=optimistic_passable, neighbors_fn=neighbors4)
        else:
            path = None

        agent._plan = agent.path_to_actions(path)

    if agent._plan:
        nxt = agent._plan[0]
        dx, dy = ACTIONS[nxt]
        if not env.passable((x+dx, y+dy)):
            agent._plan.clear()
            return "bark"
        return agent._plan.pop(0)

    return "bark"


# =====================================================================
#                           MAZE ENVIRONMENT
# =====================================================================
class MazePark(XYEnvironment):
    """
    2D maze with walls '#', free '.', start 'S', finish 'X', optional 'F' (food) and 'W' (water).
    """
    def __init__(self, layout=None, *, width=25, height=15, p_wall=0.25,
                 ensure_path=True, n_food=10, n_water=10, seed=None, fail_penalty_weight=1.0, R=1):
        if seed is not None:
            random.seed(seed)

        # Build or use given layout
        if layout is None:
            layout = self._random_maze(width, height, p_wall)
            if ensure_path:
                layout = self._carve_corridor(layout, start=(1, 1), goal=(width - 2, height - 2))
        self.layout = layout

        # Dimensions
        h = len(layout)
        w = len(layout[0]) if h else 0
        super().__init__(w, h)

        self.start = None
        self.finish = None
        self.fail_penalty_weight = fail_penalty_weight

        # Parse map
        for y, row in enumerate(layout):
            for x, ch in enumerate(row):
                if ch == '#':
                    self.add_thing(Wall(), (x, y))
                elif ch == 'S':
                    self.start = (x, y)
                elif ch == 'X':
                    self.finish = (x, y)
                    self.add_thing(Finish(), (x, y))
                elif ch == 'F':
                    self.add_thing(Food(), (x, y))
                elif ch == 'W':
                    self.add_thing(Water(), (x, y))

        if self.start is None:
            self.start = (1, 1)
        if self.finish is None:
            self.finish = (self.width - 2, self.height - 2)
            self.add_thing(Finish(), self.finish)

        # Optional items
        self._sprinkle_items(n_food, Food)
        self._sprinkle_items(n_water, Water)

        # Precompute optimal start→finish distance
        self.optimal_start_finish = self.shortest_path_len(self.start, self.finish)
        self.R = int(R)

    # Preserve agent performance if AIMA resets it on add_thing
    def add_thing(self, thing, location=None):
        prev = getattr(thing, "performance", None)
        super().add_thing(thing, location)
        if isinstance(thing, Agent) and prev is not None:
            thing.performance = prev
        if isinstance(thing, Agent) and hasattr(thing, "visited"):
            if hasattr(thing, "location") and thing.location is not None:
                thing.visited.add(thing.location)

    # ---------- helpers ----------
    @staticmethod
    def _random_maze(width=25, height=15, p_wall=0.25):
        grid = []
        for y in range(height):
            row = []
            for x in range(width):
                if x in (0, width - 1) or y in (0, height - 1):
                    row.append('#')
                else:
                    row.append('#' if random.random() < p_wall else '.')
            grid.append(''.join(row))
        # place S and X
        g = list(grid)
        g[1] = g[1][:1] + 'S' + g[1][2:]
        g[-2] = g[-2][:-2] + 'X' + g[-2][-1]
        return g

    @staticmethod
    def _carve_corridor(grid, start=(1, 1), goal=None):
        """Guarantee a path by carving an L-shape from start to goal."""
        h, w = len(grid), len(grid[0])
        if goal is None:
            goal = (w - 2, h - 2)
        g = [list(r) for r in grid]
        sx, sy = start
        gx, gy = goal
        for cx in range(min(sx, gx), max(sx, gx) + 1):
            if g[sy][cx] == '#': g[sy][cx] = '.'
        for cy in range(min(sy, gy), max(sy, gy) + 1):
            if g[cy][gx] == '#': g[cy][gx] = '.'
        g[sy][sx] = 'S'
        g[gy][gx] = 'X'
        return [''.join(r) for r in g]

    def _sprinkle_items(self, n, cls):
        placed, tries = 0, 0
        while placed < n and tries < n * 50:
            tries += 1
            x = random.randint(1, self.width - 2)
            y = random.randint(1, self.height - 2)
            ch = self.layout[y][x]
            if ch in '.FW':
                self.add_thing(cls(), (x, y))
                placed += 1

    # ---------- distance helpers ----------
    @staticmethod
    def manhattan(a, b):
        ax, ay = a; bx, by = b
        return abs(ax - bx) + abs(ay - by)

    def neighbors(self, loc):
        x, y = loc
        for nx, ny in [(x, y-1), (x, y+1), (x-1, y), (x+1, y)]:
            if self.passable((nx, ny)):
                yield (nx, ny)

    def shortest_path_len(self, start, goal):
        if start == goal:
            return 0
        q = deque([(start, 0)])
        seen = {start}
        while q:
            node, d = q.popleft()
            for nb in self.neighbors(node):
                if nb in seen: continue
                if nb == goal: return d + 1
                seen.add(nb)
                q.append((nb, d + 1))
        return None

    # ---------- API ----------
    def percept(self, agent):
        """Return {(x,y)->set(...)} for current + 4-neighborhood out to radius self.R."""
        x, y = agent.location
        view = {}
        if self.is_inbounds((x, y)):
            view[(x, y)] = {type(t).__name__ for t in self.list_things_at((x, y))}
        for d in range(1, self.R + 1):
            for nx, ny in [(x, y - d), (x, y + d), (x - d, y), (x + d, y)]:
                if self.is_inbounds((nx, ny)):
                    kinds = {type(t).__name__ for t in self.list_things_at((nx, ny))}
                    view[(nx, ny)] = kinds
        return view

    def passable(self, loc):
        return self.is_inbounds(loc) and not self.some_things_at(loc, Wall)

    def execute_action(self, agent, action):
        if not agent.alive:
            return
        x, y = agent.location
        if action == "move up":
            dest = (x, y - 1); delta = (0, -1)
        elif action == "move down":
            dest = (x, y + 1); delta = (0, 1)
        elif action == "move left":
            dest = (x - 1, y); delta = (-1, 0)
        elif action == "move right":
            dest = (x + 1, y); delta = (1, 0)
        else:
            dest = (x, y); delta = (0, 0)

        if action.startswith("move") and self.passable(dest):
            agent.move(*delta)
            agent.performance -= 1
        elif action == "eat":
            items = self.list_things_at(agent.location, tclass=Food)
            if items and agent.eat(items[0]):
                agent.performance += 5
                self.delete_thing(items[0])
        elif action == "drink":
            items = self.list_things_at(agent.location, tclass=Water)
            if items and agent.drink(items[0]):
                agent.performance += 3
                self.delete_thing(items[0])
        elif action == "poo":
            agent.poo()
            self.add_thing(Soil(), location=agent.location)

        elif action == "bark":
            agent.bark()
            x, y = agent.location
            agent.stuck = not any(self.passable((x + dx, y + dy)) for dx, dy in ACTIONS.values())

        # finish?
        if self.finish and agent.location == self.finish:
            logger.info(f"{agent} reached the finish at {self.finish}!")
            agent.alive = False
            return

        # death by energy -> add distance-based penalty
        if agent.performance <= 0:
            bfs_dist = self.shortest_path_len(agent.location, self.finish)
            dist = bfs_dist if bfs_dist is not None else (
                self.manhattan(agent.location, self.finish) + (self.width * self.height)
            )
            agent.performance -= self.fail_penalty_weight * dist
            logger.info(f"{agent} ran out of energy at {agent.location} (penalized by distance {dist})")
            agent.alive = False

    def is_done(self):
        finish_reached = self.finish and any(a.location == self.finish for a in self.agents)
        dead_agents = not any(a.is_alive() for a in self.agents)
        return finish_reached or dead_agents


# =====================================================================
#                              GENERATOR
# =====================================================================
def generator_grid(rows=41, cols=41, sleep_sec=0.0):
    """Return a NumPy grid: 0=wall, 1=path, 2=start, 3=goal, 4=carving-head (path)."""
    def is_in_map(pos, grid_dim):
        max_x, max_y = grid_dim
        x, y = pos
        return (0 <= x <= max_x) and (0 <= y <= max_y)

    def possible_next_steps(grid_dim, last_pos):
        x_pos, y_pos = last_pos
        ops1 = [(0,1),(0,-1),(1,0),(-1,0)]
        ops2 = [(0,2),(0,-2),(2,0),(-2,0)]
        out = []
        for (dx1,dy1),(dx2,dy2) in zip(ops1, ops2):
            p1=(x_pos+dx1, y_pos+dy1)
            p2=(x_pos+dx2, y_pos+dy2)
            if is_in_map(p1, (rows-1, cols-1)) and is_in_map(p2, (rows-1, cols-1)):
                out.append([p1, p2])
        return out

    grid = np.zeros((rows, cols))
    last_pos = (0, 0)
    pos_history = [last_pos]
    back_step = 0
    grid[0, 0] = 2
    grid[-1, -1] = 3
    done = False

    while not done:
        x, y = last_pos
        grid[x, y] = 1
        poss = possible_next_steps((rows-1, cols-1), last_pos)

        valid = []
        for (x1,y1), (x2,y2) in poss:
            not_white = (grid[x1,y1] != 1) and (grid[x2,y2] != 1)
            not_green = (grid[x1,y1] != 2) and (grid[x2,y2] != 2)
            if not_white and not_green:
                valid.append([(x1,y1), (x2,y2)])

        if len(valid) == 0:
            last_pos = pos_history[-2 - back_step]
            if last_pos == (0, 0):
                done = True
                break
            back_step += 1
        else:
            back_step = 0
            step = valid[0] if len(valid) == 1 else valid[randint(0, len(valid))]
            (x1,y1), (x2,y2) = step
            grid[x1,y1] = 1
            grid[x2,y2] = 4
            last_pos = (x2,y2)
            if last_pos not in pos_history:
                pos_history.append(last_pos)

        if sleep_sec > 0:
            time.sleep(sleep_sec)
    return grid


def grid_to_layout(grid: np.ndarray):
    """Convert 0/1/2/3/4 grid to ASCII layout ['#','.', 'S','X'] rows."""
    h, w = grid.shape
    lines = []
    for r in range(h):
        row_chars = []
        for c in range(w):
            v = int(grid[r, c])
            if   v == 0: ch = '#'
            elif v == 1: ch = '.'
            elif v == 2: ch = 'S'
            elif v == 3: ch = 'X'
            else:        ch = '.'
            row_chars.append(ch)
        lines.append(''.join(row_chars))
    return lines


# =====================================================================
#                              VISUALIZER
# =====================================================================

"""
Source : https://github.com/raulorteg/ai-maze-python/blob/master/visualize.py

# Visualizer inspired by:
# Raul Ortega, "visualize.py" (ai-maze-python)
# https://github.com/raulorteg/ai-maze-python/blob/master/visualize.py
# Adaptations in this file:
# - Animated step loop driven by an environment and agent
# - Trail coloring for visited cells; drawing of Food/Water/Soil
# - Timestamped screenshot save + optional base64 return
# - Run summary (performance, steps, visited_count, etc.)
# - Logging instead of print; parameterized sizing

"""
def run_with_viz(env, dog, step_fn, fps=30, cell=16, margin=1, run_id=1,
                 save_base64=False, out_dir="runs", agent_name="agent"):
    pygame.init()
    W = (cell+margin)*env.width + margin
    H = (cell+margin)*env.height + margin
    os.makedirs(out_dir, exist_ok=True)

    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"Maze / {agent_name} (run {run_id})")
    clock = pygame.time.Clock()

    black=(0,0,0); white=(255,255,255); green=(50,205,50)
    red=(255,99,71); gray=(200,200,200); blue=(40,160,255)
    brown = (139, 108, 66)
    food=(255,220,120); water=(120,180,255)
    trail=(180,160,255)

    color_map = {'#': black, '.': white, 'S': green, 'X': red, 'F': food, 'W': water}
    visited = set()

    def draw_maze():
        screen.fill(gray)
        for y, row in enumerate(env.layout):
            for x, ch in enumerate(row):
                color = trail if ((x, y) in visited and ch in '.SWFX') else color_map.get(ch, white)
                pygame.draw.rect(screen, color,
                                 ((margin+cell)*x+margin, (margin+cell)*y+margin, cell, cell))
        for t in env.things:
            if   isinstance(t, Food):  c = food
            elif isinstance(t, Water): c = water
            elif isinstance(t, Soil):  c = brown
            else: continue
            tx, ty = t.location
            pygame.draw.rect(screen, c, ((margin+cell)*tx+margin, (margin+cell)*ty+margin, cell, cell))

    def draw_dog():
        x, y = dog.location
        pygame.draw.rect(screen, blue, ((margin+cell)*x+margin, (margin+cell)*y+margin, cell, cell))

    running = True
    reason = "finished"
    while running and not env.is_done():
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                reason = "quit"
        visited.add(dog.location)
        step_fn()
        draw_maze()
        draw_dog()
        pygame.display.flip()
        clock.tick(fps)

    draw_maze()
    draw_dog()
    pygame.display.flip()

    # Safe timestamp for filenames
    ts = time.strftime("%m:%d_%Hh%M", time.gmtime())
    png_path = os.path.join(out_dir, f"maze_run_{run_id}_{agent_name}_{ts}.png")

    os.makedirs(out_dir, exist_ok=True)
    try:
        pygame.image.save(screen, png_path)
    except Exception as e:
        logger.warning(f"Failed to save screenshot: {e}")
        png_path = None

    pygame.quit()

    png_b64 = None
    if save_base64 and png_path and os.path.exists(png_path):
        with open(png_path, "rb") as f:
            png_b64 = base64.b64encode(f.read()).decode("ascii")

    summary = {
        "run_id": run_id,
        "performance": dog.performance,
        "finished": (env.finish and dog.location == env.finish),
        "location": dog.location,
        "steps": getattr(dog, "steps", None),
        "visited_count": len(visited),
        "screenshot_path": png_path,
        "screenshot_base64": png_b64,
        "reason": reason,
        "barks": getattr(dog, "barks", 0),
        "stuck": bool(getattr(dog, "stuck", False)),
    }
    return summary

# =====================================================================
#                                REPORT GRAPH
# =====================================================================


def report(out_file, show=True, save_png=None):

    try:
        df = pd.read_json(out_file)
    except Exception as e:
        logger.error(f"Could not read JSON '{out_file}': {e}")
        return None

    # 1) require core rows (as your original function)
    for row in ("performance", "steps", "visited_count"):
        if row not in df.index:
            logger.error(f"Missing row '{row}' in report file.")
            return None

    def _avg_by_agent(row):
        """
        Group by agent only:
          - If a column looks like 'agent|40x30|p0.25|seed1234|run17', keep only 'agent'.
          - If a column looks like 'agent_run_3', strip the trailing run suffix.
        """
        s = pd.to_numeric(row, errors='coerce').dropna()
        if s.empty:
            return pd.Series(dtype=float)

        def agent_only(colname: str) -> str:
            name = str(colname)
            # drop everything after the first '|', if present
            if '|' in name:
                name = name.split('|', 1)[0]
            # strip trailing _run_#
            name = re.sub(r'_run_\d+$', '', name)
            return name

        base = s.index.to_series().map(agent_only)
        return s.groupby(base).mean()

    # 2) aggregate (always)
    perf    = _avg_by_agent(df.loc['performance']).rename('performance')
    steps   = _avg_by_agent(df.loc['steps']).rename('steps')
    visited = _avg_by_agent(df.loc['visited_count']).rename('visited_count')

    # Optional metrics (only if the row exists)
    series_to_concat = [perf, steps, visited]
    plot_specs = [
        ("performance", "Average Performance per Agent", "Performance (higher is better)", False),
        ("steps", "Average Steps per Agent", "Steps (lower is better)", False),
        ("visited_count", "Average Visited Cells per Agent", "Visited cells", False),
    ]

    if 'finished' in df.index:
        finished = _avg_by_agent(df.loc['finished']).rename('finish_rate')  # 0..1
        series_to_concat.append(finished)
        plot_specs.append(("finish_rate", "Finish Rate", "Percent", True))

    if 'stuck' in df.index:
        stuck_rate = _avg_by_agent(df.loc['stuck']).rename('stuck_rate')    # 0..1
        series_to_concat.append(stuck_rate)
        plot_specs.append(("stuck_rate", "Stuck Rate (barked at least once)", "Percent", True))

    if 'barks' in df.index:
        barks = _avg_by_agent(df.loc['barks']).rename('barks')
        series_to_concat.append(barks)
        plot_specs.append(("barks", "Average Barks per Run", "Barks", False))

    if 'runtime_sec' in df.index:
        runtime = _avg_by_agent(df.loc['runtime_sec']).rename('runtime_sec')
        series_to_concat.append(runtime)
        plot_specs.append(("runtime_sec", "Average Runtime", "Seconds", False))

    # Build summary table and save for analyse
    summary = pd.concat(series_to_concat, axis=1)
    # --- Save CSV for analysis ---
    try:
        csv_path = str(Path(out_file).with_suffix(".csv"))
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

        summary_to_save = summary.copy()
        summary_to_save.index.name = "agent"
        summary_to_save = summary_to_save.reset_index()

        summary_to_save.to_csv(csv_path, index=False)
        logger.info(f"Wrote {csv_path}")
    except Exception as e:
        logger.error(f"Could not write CSV: {e}")

    # Derived metric: efficiency = performance / steps (when both present and >0)
    with pd.option_context('mode.use_inf_as_na', True):
        summary['perf_per_step'] = (summary['performance'] / summary['steps']).replace([np.inf, -np.inf], np.nan)
    plot_specs.append(("perf_per_step", "Efficiency (Performance / Step)", "Perf per step", False))

    # Clean + sort
    summary = summary.sort_values('performance', ascending=False)
    summary.index.name = 'agent'

    if summary.empty:
        logger.warning("No numeric data to plot.")
        return None

    # 3) plot dynamically (3 per row)
    # Keep only plots for columns that actually exist
    plot_specs = [ps for ps in plot_specs if ps[0] in summary.columns]

    n = len(plot_specs)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.6*cols, 4.8*rows), constrained_layout=True)
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    order = summary.index
    for ax, (col, title, ylabel, is_percent) in zip(axes, plot_specs):
        vals = summary[col].reindex(order)
        if is_percent:
            ax.bar(order, (vals * 100.0).values)
        else:
            ax.bar(order, vals.values)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis='x', labelrotation=45)

    # Hide any unused axes (when n < rows*cols)
    for ax in axes[n:]:
        ax.axis('off')

    # 4) save/show with error logging
    if save_png is None:
        save_png = str(Path(out_file).with_suffix("")) + "_graph.png"

    try:
        os.makedirs(os.path.dirname(save_png) or ".", exist_ok=True)
        fig.savefig(save_png)
        logger.info(f"Saved report figure: {save_png}")
    except Exception as e:
        logger.error(f"Failed to save report figure to '{save_png}': {e}")

    try:
        if show:
            plt.show()
    except Exception as e:
        logger.error(f"Failed to display report figure: {e}")
    finally:
        plt.close(fig)

    return summary


# =====================================================================
#                                BENCHMARK
# =====================================================================


def run_benchmark_preset(args, mode="basic"):
    sizes = [(20, 15), (40, 30), (80, 60)]
    densities = [0.15, 0.25, 0.35]

    if mode == "complex":
        agents = [
            "planner_dfs", "planner_bfs", "planner_ucs",
            "planner_greedy", "planner_astar", "planner_wastar",
            "unknown_dfs", "unknown_bfs", "unknown_ucs",
            "unknown_greedy", "unknown_astar", "unknown_wastar",
        ]
    else:
        # three agents for Q1.1
        agents = ["blind", "view", "planner_bfs"]

    seeds = [1234, 5678, 9999]
    out_all = {}

    run_idx = 0
    total = len(sizes) * len(densities) * len(agents) * len(seeds)
    for (w, h) in sizes:
        for p in densities:
            for a in agents:
                for s in seeds:
                    run_idx += 1
                    logger.info(f"[{run_idx}/{total}] agent={a} size={w}x{h} dens={p} seed={s}")

                    # Build a fresh layout per (w,h,p,s)
                    env0 = MazePark(width=w, height=h, p_wall=p,
                                    ensure_path=bool(args.ensure_path),
                                    seed=s, fail_penalty_weight=args.fail_penalty_weight)
                    layout = env0.layout
                    agent_energy = args.energy

                    def _one():
                        env = MazePark(layout=layout, n_food=args.n_food, n_water=args.n_water,
                                       seed=s, fail_penalty_weight=args.fail_penalty_weight, R=args.radius)
                        dog = make_agent(a, agent_energy)
                        env.add_thing(dog, env.start)

                        t0 = time.perf_counter()
                        try:
                            while not env.is_done():
                                percepts = env.percept(dog)
                                action = dog.decide(percepts, env)
                                env.execute_action(dog, action)
                        except Exception as e:
                            logger.exception(f"Run error (agent={a}, {w}x{h}, p={p}, seed={s}): {e}")
                        t1 = time.perf_counter()

                        return {
                            "performance": float(dog.performance),
                            "finished": bool(env.finish and dog.location == env.finish),
                            "steps": float(getattr(dog, "steps", float("nan"))),
                            "visited_count": float(len(getattr(dog, "visited", []))),
                            "runtime_sec": float(t1 - t0),
                            "barks": int(getattr(dog, "barks", 0)),
                            "stuck": bool(getattr(dog, "stuck", False)),
                        }

                    res = _one()
                    key = f"{a}|{w}x{h}|p{p}|seed{s}|run{run_idx}"
                    out_all[key] = res

    # ---- write benchmark JSON (key -> metrics) ----
    out_file = args.out_json
    try:
        with open(out_file, "r") as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}
    existing.update(out_all)
    with open(out_file, "w") as f:
        json.dump(existing, f, indent=2)
    logger.info(f"[benchmark] Saved {len(out_all)} runs to {out_file}")

    # ---- convert to row-indexed JSON for your existing report() ----
    def _to_row_indexed_for_report(in_path, out_path=None):
        with open(in_path, "r") as f:
            raw = json.load(f)

        # stable order for runs (sorted keys)
        items = sorted(raw.items(), key=lambda kv: kv[0])

        cols = {}
        for i, (key, vals) in enumerate(items, start=1):
            agent = key.split("|", 1)[0]
            col_name = f"{agent}_run_{i}"
            cols[col_name] = {
                "performance": vals.get("performance"),
                "steps": vals.get("steps"),
                "visited_count": vals.get("visited_count"),
                "finished": float(vals.get("finished", False)),
                "stuck": 1.0 if vals.get("stuck") else 0.0,  # boolean as numeric row
                "barks": float(vals.get("barks", 0)),  # optional count row
            }

        df = pd.DataFrame(cols)
        if out_path is None:
            out_path = str(Path(in_path).with_name(Path(in_path).stem + "_rowindexed.json"))
        df.to_json(out_path)
        return out_path

    rowjson = _to_row_indexed_for_report(out_file)
    return rowjson

# =====================================================================
#                                CLI
# =====================================================================

# -------------------- CLI Registry --------------------
AGENT_REGISTRY = {
    # Simple baselines
    "blind": (BlindDog,  blind_dog_program_2d),
    "view":  (BigViewDog, view_dog_program_2d),
}

def _planner(name):
    return (lambda **k: PlannerDog(planner=name, **k), planner_program)

def _unknown(name):
    return (lambda **k: UnknownPlannerDog(planner=name, **k), unknown_planner_program)

# Known-goal planners (true map, goal known)
AGENT_REGISTRY.update({
    "planner_dfs":    _planner("dfs"),
    "planner_bfs":    _planner("bfs"),
    "planner_ucs":    _planner("ucs"),
    "planner_greedy": _planner("greedy"),
    "planner_astar":  _planner("astar"),
    "planner_wastar": _planner("wastar"),
})

# Unknown-goal explorers (frontier search; informed & uninformed variants)
AGENT_REGISTRY.update({
    "unknown_dfs":    _unknown("dfs"),
    "unknown_bfs":    _unknown("bfs"),
    "unknown_ucs":    _unknown("ucs"),
    "unknown_greedy": _unknown("greedy"),
    "unknown_astar":  _unknown("astar"),
    "unknown_wastar": _unknown("wastar"),
})

# Aliases for convenience/back-compat
AGENT_REGISTRY.update({
    "explore":          _unknown("bfs"),  # unknown-goal BFS
    "bfs_unknown_goal": _unknown("bfs"),
})

def make_agent(kind, energy):
    factory_or_cls, prog = AGENT_REGISTRY[kind]
    return factory_or_cls(program=prog, energy=energy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["auto", "generator"], default="auto")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--height", type=int, default=25)
    parser.add_argument("--p_wall", type=float, default=0.25)
    parser.add_argument("--ensure_path", type=int, default=1)
    parser.add_argument("--n_food", type=int, default=10)
    parser.add_argument("--n_water", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--viz", type=int, default=-1,
                        help="Visualize first N runs globally (0=headless, -1=all)")
    parser.add_argument("--runs", type=int, default=3,
                        help="Number of runs per agent (default: 1)")
    parser.add_argument("--save_base64", type=int, default=0)
    parser.add_argument("--fail_penalty_weight", type=float, default=1.0)
    parser.add_argument("--out_json", type=str, default="agent_scores.json")
    parser.add_argument("--out_dir", type=str, default="runs")
    parser.add_argument("--radius", "-R", type=int, default=1,
                        help="Perception radius (Manhattan in 4 directions)")
    parser.add_argument("--energy", type=int, default=300)
    parser.add_argument("--agent", choices=list(AGENT_REGISTRY.keys()), default="planner_bfs",
                        help="Agent to run when --agent_order is not given")
    parser.add_argument("--agent_order", type=str, default="",
                        help='Comma list like "planner_bfs:3,planner_astar:3,unknown_bfs:3"')
    parser.add_argument("--preset", choices=["none", "benchmark_basic", "benchmark_complex"], default="benchmark_complex")

    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)

    if args.preset == "benchmark_basic":
        rowjson = run_benchmark_preset(args, mode="basic")
        report(rowjson, show=False, save_png="agent_scores_report.png")
        return

    if args.preset == "benchmark_complex":
        rowjson = run_benchmark_preset(args, mode="complex")
        report(rowjson, show=False, save_png="agent_scores_report.png")
        return

    def parse_blocks(s):
        """Return list[(agent_name, explicit_count_or_None)]."""
        if not s:
            return [(name, None) for name in AGENT_REGISTRY.keys()]
        out = []
        for part in s.split(","):
            name, count = part.split(":")
            name = name.strip().lower()
            if name not in AGENT_REGISTRY:
                raise ValueError(f"Unknown agent '{name}'. Choose from {list(AGENT_REGISTRY.keys())}.")
            out.append((name, int(count)))
        return out

    try:
        blocks = parse_blocks(args.agent_order)
    except Exception as e:
        logger.error(f"Error in --agent_order: {e}")
        return

    def should_viz(global_run_idx: int) -> bool:
        if args.viz < 0:   # visualize all
            return True
        return global_run_idx <= args.viz

    # ---- build layout ----
    def validate_layout(layout):
        if not layout or not all(isinstance(r, str) for r in layout):
            raise ValueError("Layout is empty or not a list of strings.")
        w = len(layout[0])
        if any(len(r) != w for r in layout):
            raise ValueError("Layout rows must be rectangular (all same length).")
        if w < 3 or len(layout) < 3:
            raise ValueError("Layout must be at least 3x3.")
        has_s = any('S' in r for r in layout)
        has_x = any('X' in r for r in layout)
        if not (has_s and has_x):
            raise ValueError("Layout must contain both 'S' (start) and 'X' (finish).")

    if args.mode == "auto":
        env0 = MazePark(width=args.width, height=args.height, p_wall=args.p_wall,
                        ensure_path=bool(args.ensure_path), n_food=0, n_water=0,
                        seed=args.seed, fail_penalty_weight=args.fail_penalty_weight)
        layout = env0.layout
        validate_layout(layout)
    elif args.mode == "generator":
        grid = generator_grid(rows=args.height, cols=args.width)
        if grid is None or getattr(grid, "size", 0) == 0:
            raise RuntimeError("Generator returned empty grid.")
        layout = grid_to_layout(grid)
        validate_layout(layout)
    else:
        raise ValueError(f"Unsupported mode '{args.mode}'. Use 'auto' or 'generator'.")

    def run_once(run_idx: int, agent_name: str, energy=120):
        env = MazePark(
            layout=layout,
            n_food=args.n_food,
            n_water=args.n_water,
            seed=args.seed,
            fail_penalty_weight=args.fail_penalty_weight,
            R=args.radius,
        )

        dog = make_agent(agent_name, energy)
        env.add_thing(dog, env.start)

        # per-run RNG (varied but reproducible)
        random.seed(args.seed + run_idx)
        np.random.seed(args.seed + run_idx)

        def one_step():
            percepts = env.percept(dog)
            action = dog.decide(percepts, env)
            env.execute_action(dog, action)

        if should_viz(run_idx):
            return run_with_viz(env, dog, one_step, fps=20, cell=18, run_id=run_idx,
                                save_base64=bool(args.save_base64), out_dir=args.out_dir, agent_name=agent_name)
        else:
            for _ in range(args.steps):
                if env.is_done(): break
                one_step()
            return {
                "run_id": run_idx,
                "performance": dog.performance,
                "finished": (env.finish and dog.location == env.finish),
                "location": dog.location,
                "steps": getattr(dog, "steps", None),
                "visited_count": None,
                "screenshot_path": None,
                "screenshot_base64": None,
                "barks": getattr(dog, "barks", 0),
                "stuck": bool(getattr(dog, "stuck", False)),
                "reason": "finished" if (not dog.alive and dog.location == env.finish)
                          else ("dead" if not dog.alive else "step_limit")
            }

    os.makedirs(args.out_dir, exist_ok=True)
    scores = {}
    global_idx = 0

    for agent_name, count in blocks:
        runs_for_this_agent = args.runs if count is None else count
        logger.info(f"\n=== Running {runs_for_this_agent} run(s) with agent: {agent_name} ===")
        for j in range(1, runs_for_this_agent + 1):
            global_idx += 1
            res = run_once(global_idx, agent_name, energy=args.energy)
            key = f"{agent_name}_run_{j}"
            scores[key] = {
                "performance": res["performance"],
                "finished": res["finished"],
                "location": res["location"],
                "steps": res["steps"],
                "visited_count": res["visited_count"],
                "screenshot_path": res["screenshot_path"],
                "barks": res.get("barks", 0),
                "stuck": res.get("stuck", False),
            }
            logger.info(f"[{agent_name}] Run {j}: perf={res['performance']} finished={res['finished']} "
                  f"loc={res['location']} shot={res['screenshot_path']}")

    # Save/merge to JSON
    out_file = args.out_json
    try:
        with open(out_file, "r") as f:
            existing = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing = {}
    existing.update(scores)
    with open(out_file, "w") as f:
        json.dump(existing, f, indent=4)

    logger.info(f"\nScores saved to {out_file}")
    logger.info("Done.")

    #plot the report
    report(out_file)


if __name__ == "__main__":
    main()
