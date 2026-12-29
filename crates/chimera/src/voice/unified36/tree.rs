//! Incidence and symbolic elimination for the unified 88-node tree. Each
//! node owns its incoming edge. The reservoir has no dynamic pressure row.
pub const N: usize = 88;
pub const TR: usize = 58;
pub const SUB: usize = 75;
pub const PORTS: [usize; 10] = [TR, 0, 36, 79, 82, 83, 84, 85, 86, 87];
pub const PARENT: [usize; N] = {
    let mut p = [0; N];
    let mut i = 1;
    while i < N {
        p[i] = i - 1;
        i += 1;
    }
    p[0] = SUB;
    p[36] = 17;
    p[TR] = N;
    p[76] = 5;
    p[79] = 5;
    p[82] = 9;
    p[83] = 1;
    p[84] = 30;
    p[85] = 25;
    p[86] = 46;
    p[87] = 40;
    p
};
pub const KIDS: [[usize; 3]; N] = {
    let mut k = [[N; 3]; N];
    let mut i = 0;
    while i < N {
        if i != TR {
            let j = PARENT[i];
            let mut z = 0;
            while k[j][z] != N {
                z += 1;
            }
            k[j][z] = i;
        }
        i += 1;
    }
    k
};
pub const DEGREE: [usize; N] = {
    let mut d = [1; N];
    let mut i = 0;
    while i < N {
        if i != TR {
            d[PARENT[i]] += 1;
        }
        i += 1;
    }
    d
};

// Match a4_compact.schedule's elimination order, including the order of
// additions at a fork. Symbolic work happens at compile time.
#[derive(Clone, Copy, Default)]
pub struct Row {
    pub node: usize,
    pub count: usize,
    pub links: [(usize, usize); 2], // (neighbor, weight index)
    pub fill: usize,
}
const fn schedule(axial: bool) -> [Row; N] {
    let mut adj = [[(0, 0); 4]; N];
    let mut degree = [0; N];
    let mut i = 0;
    while i < N {
        let j = PARENT[i];
        if j < N && (!axial || (i >= 1 && i < 36)) {
            adj[i][degree[i]] = (j, i);
            adj[j][degree[j]] = (i, i);
            degree[i] += 1;
            degree[j] += 1;
        }
        i += 1;
    }
    let mut rows = [Row {
        node: 0,
        count: 0,
        links: [(0, 0); 2],
        fill: 0,
    }; N];
    let mut n = 0;
    let mut fill = N;
    while n < N {
        let start = n;
        let mut blocked = [false; N];
        let mut d = 0;
        while d <= 2 {
            let mut i = 0;
            while i < N {
                if degree[i] == d && !blocked[i] {
                    rows[n] = Row {
                        node: i,
                        count: d,
                        links: [adj[i][0], adj[i][1]],
                        fill,
                    };
                    let mut k = 0;
                    while k < d {
                        blocked[adj[i][k].0] = true;
                        k += 1;
                    }
                    if d == 2 {
                        fill += 1;
                    }
                    n += 1;
                }
                i += 1;
            }
            d += 1;
        }
        assert!(n > start && fill <= 160);
        let mut r = start;
        while r < n {
            let row = rows[r];
            degree[row.node] = N;
            let mut z = 0;
            while z < row.count {
                let j = row.links[z].0;
                let mut k = 0;
                while adj[j][k].0 != row.node {
                    k += 1;
                }
                degree[j] -= 1;
                while k < degree[j] {
                    adj[j][k] = adj[j][k + 1];
                    k += 1;
                }
                if row.count == 2 {
                    adj[j][k] = (row.links[1 - z].0, row.fill);
                    degree[j] += 1;
                }
                z += 1;
            }
            r += 1;
        }
    }
    rows
}
pub static AXIAL: [Row; N] = schedule(true);
pub static TREE: [Row; N] = schedule(false);
