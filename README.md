# MTU-AI-master-MazePark-AIMA-Search

**Maze generation, pathfinding agents & search benchmarking (AIMA-based)**

MazeSearchLab is a Python project that explores **classical AI search algorithms** in a 2D maze environment.  
It combines **maze generation**, **agent-based navigation**, **visualization with Pygame**, and **benchmarking/reporting** to compare search strategies under different conditions.

The project is built around **AIMA-Python** concepts and is suitable for:
- AI / Search coursework
- Demonstrating uninformed vs informed search
- Studying exploration with unknown goals
- Benchmarking agent performance in grid environments

---

## 🚀 Features

### Maze Environment
- Random maze generation or generator-based carving
- ASCII-based layouts (`# . S X`)
- Optional guaranteed path from start (`S`) to goal (`X`)
- Food and water tiles that restore energy
- Energy-based termination with distance penalty

### Agent Types

#### Baseline Agents
- **blind** — random movement with minimal logic
- **view** — local greedy agent with memory of visited cells

#### Known-Goal Search Agents
(Goal location known from the start)
- DFS
- BFS
- Uniform Cost Search
- Greedy Best-First Search
- A*
- Weighted A*

#### Unknown-Goal Explorer Agents
(Goal must be discovered first)
- DFS / BFS / UCS
- Greedy / A* / Weighted A*
- Frontier-based exploration on an *optimistic map*
- Automatic replanning once the goal is perceived

---

## 🧠 Algorithms Used

- Depth-First Search (DFS)
- Breadth-First Search (BFS)
- Uniform Cost Search (UCS)
- Greedy Best-First Search
- A* Search
- Weighted A*
- Frontier-based exploration (unknown goal)

All planners are implemented using **AIMA-Python search abstractions**.

---

## 📦 Requirements

### Python dependencies
```bash
pip install pygame numpy pandas matplotlib
