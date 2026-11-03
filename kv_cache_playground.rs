// Standalone learning exercise: no model, GPU, or Uzu dependencies.
// Store one attention head's K/V rows in flat buffers before adding attention.

#[derive(Debug)]
struct KvCache {
    head_dim: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl KvCache {
    fn new(head_dim: usize) -> Self {
        assert!(head_dim > 0, "head_dim must be positive");
        Self {
            head_dim,
            keys: Vec::new(),
            values: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        todo!("count token rows, not individual f32 elements")
    }

    fn push(
        &mut self,
        key: &[f32],
        value: &[f32],
    ) {
        assert_eq!(key.len(), self.head_dim, "key dimension mismatch");
        assert_eq!(value.len(), self.head_dim, "value dimension mismatch");
        todo!("append both rows into the flat buffers")
    }

    fn key(
        &self,
        position: usize,
    ) -> &[f32] {
        todo!("borrow key row {position}, without allocating")
    }

    fn value(
        &self,
        position: usize,
    ) -> &[f32] {
        todo!("borrow value row {position}, without allocating")
    }
}

fn main() {
    let mut cache = KvCache::new(2);
    cache.push(&[1.0, 2.0], &[10.0, 20.0]);
    cache.push(&[3.0, 4.0], &[30.0, 40.0]);

    println!("Cached tokens: {}", cache.len());
    for position in 0..cache.len() {
        println!("position {position}: K={:?}, V={:?}", cache.key(position), cache.value(position));
    }
}

#[cfg(test)]
mod tests {
    use super::KvCache;

    #[test]
    fn starts_empty() {
        let cache = KvCache::new(2);
        assert_eq!(cache.len(), 0);
        assert!(cache.keys.is_empty());
        assert!(cache.values.is_empty());
    }

    #[test]
    fn appending_preserves_old_rows() {
        let mut cache = KvCache::new(2);
        cache.push(&[1.0, 2.0], &[10.0, 20.0]);
        cache.push(&[3.0, 4.0], &[30.0, 40.0]);

        assert_eq!(cache.len(), 2);
        assert_eq!(cache.keys, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(cache.values, [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(cache.key(0), &[1.0, 2.0]);
        assert_eq!(cache.value(0), &[10.0, 20.0]);
        assert_eq!(cache.key(1), &[3.0, 4.0]);
        assert_eq!(cache.value(1), &[30.0, 40.0]);
    }

    #[test]
    #[should_panic(expected = "key dimension mismatch")]
    fn rejects_wrong_key_dimension() {
        let mut cache = KvCache::new(2);
        cache.push(&[1.0], &[10.0, 20.0]);
    }
}
