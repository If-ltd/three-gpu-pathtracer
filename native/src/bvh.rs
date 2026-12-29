// Binned SAH. Leaves address contiguous runs of reordered world-space triangles.
// Internal nodes store the left child. Its sibling is allocated alongside it.
use super::VERTEX_BYTES;

const BINS: usize = 12;
const LEAF: usize = 4;

#[derive(Clone, Copy)]
struct Bounds {
    lo: [f32; 3],
    hi: [f32; 3],
}
impl Bounds {
    const EMPTY: Self = Self {
        lo: [f32::INFINITY; 3],
        hi: [f32::NEG_INFINITY; 3],
    };
    fn include(&mut self, other: Self) {
        for a in 0..3 {
            self.lo[a] = self.lo[a].min(other.lo[a]);
            self.hi[a] = self.hi[a].max(other.hi[a]);
        }
    }
    fn area(self) -> f32 {
        let [x, y, z] = std::array::from_fn(|a| self.hi[a] - self.lo[a]);
        x * y + y * z + z * x
    }
}
struct Primitive {
    id: usize,
    bounds: Bounds,
    center: [f32; 3],
}
#[derive(Clone, Copy)]
struct Node {
    bounds: Bounds,
    first: u32,
    count: u32,
}
const EMPTY: Node = Node {
    bounds: Bounds::EMPTY,
    first: 0,
    count: 0,
};

fn split(nodes: &mut Vec<Node>, index: usize, prims: &mut [Primitive], offset: usize, depth: u32) {
    let mut bounds = Bounds::EMPTY;
    let mut centers = Bounds::EMPTY;
    for p in prims.iter() {
        bounds.include(p.bounds);
        centers.include(Bounds {
            lo: p.center,
            hi: p.center,
        });
    }
    nodes[index] = Node {
        bounds,
        first: offset as u32,
        count: prims.len() as u32,
    };
    // Reserve one stack slot for each possible deferred sibling in the shader.
    if prims.len() <= LEAF || depth >= 31 {
        return;
    }
    let mut best = None;
    let mut cost = bounds.area() * prims.len() as f32;
    for a in 0..3 {
        let range = centers.hi[a] - centers.lo[a];
        if range <= 0. {
            continue;
        }
        let scale = BINS as f32 / range;
        let mut bins = [EMPTY; BINS];
        for p in prims.iter() {
            let b = (((p.center[a] - centers.lo[a]) * scale) as usize).min(BINS - 1);
            bins[b].count += 1;
            bins[b].bounds.include(p.bounds);
        }
        let mut right = [EMPTY; BINS];
        let mut r = EMPTY;
        for b in (1..BINS).rev() {
            r.bounds.include(bins[b].bounds);
            r.count += bins[b].count;
            right[b] = r;
        }
        let mut l = EMPTY;
        for b in 1..BINS {
            l.bounds.include(bins[b - 1].bounds);
            l.count += bins[b - 1].count;
            let r = right[b];
            if l.count == 0 || r.count == 0 {
                continue;
            }
            let c = l.bounds.area() * l.count as f32 + r.bounds.area() * r.count as f32;
            if c < cost {
                cost = c;
                best = Some((a, scale, b));
            }
        }
    }
    let Some((axis, scale, cut)) = best else {
        return;
    };
    let mut mid = 0;
    for i in 0..prims.len() {
        if (prims[i].center[axis] - centers.lo[axis]) * scale < cut as f32 {
            prims.swap(i, mid);
            mid += 1;
        }
    }
    if mid == 0 || mid == prims.len() {
        return;
    }
    let child = nodes.len();
    nodes.extend([EMPTY; 2]);
    nodes[index].first = child as u32;
    nodes[index].count = 0;
    let (left, right) = prims.split_at_mut(mid);
    split(nodes, child, left, offset, depth + 1);
    split(nodes, child + 1, right, offset + mid, depth + 1);
}

pub fn build(vertices: &mut Vec<u8>) -> Vec<u8> {
    build_strided(vertices, VERTEX_BYTES)
}

pub fn build_strided(vertices: &mut Vec<u8>, stride: usize) -> Vec<u8> {
    let tri = 3 * stride;
    let mut prims: Vec<_> = vertices
        .chunks_exact(tri)
        .enumerate()
        .map(|(id, t)| {
            let mut bounds = Bounds::EMPTY;
            for v in t.chunks_exact(stride) {
                let p = std::array::from_fn(|i| {
                    f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap())
                });
                bounds.include(Bounds { lo: p, hi: p });
            }
            Primitive {
                id,
                bounds,
                center: std::array::from_fn(|i| (bounds.hi[i] + bounds.lo[i]) * 0.5),
            }
        })
        .collect();
    let mut nodes = vec![EMPTY];
    split(&mut nodes, 0, &mut prims, 0, 0);
    let mut reordered = Vec::with_capacity(vertices.len());
    for p in prims {
        reordered.extend_from_slice(&vertices[p.id * tri..(p.id + 1) * tri]);
    }
    *vertices = reordered;
    let mut bytes = Vec::with_capacity(32 * nodes.len());
    for n in nodes {
        for x in n.bounds.lo {
            bytes.extend(x.to_le_bytes());
        }
        bytes.extend(n.first.to_le_bytes());
        for x in n.bounds.hi {
            bytes.extend(x.to_le_bytes());
        }
        bytes.extend(n.count.to_le_bytes());
    }
    bytes
}
