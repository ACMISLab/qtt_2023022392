/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1767
 * Dataset record id: teacher::codenet_3f1ef1144b52a7a2_variant_b::grounded_direct_v1
 * sample_id: codenet_3f1ef1144b52a7a2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int find_grid_component_centroids(const int *grid, int rows, int cols,
                                  int start_row, int start_col,
                                  int *parent, int *order, int *queue, int *subtree,
                                  int *centroid_rows, int *centroid_cols) {
    if (!grid || !parent || !order || !queue || !subtree || !centroid_rows || !centroid_cols) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) return 0;

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        parent[i] = -2;
        subtree[i] = 0;
        ++i;
    }

    int start = start_row * cols + start_col;
    if (grid[start] == 0) return 0;

    int head = 0, tail = 0, count = 0;
    parent[start] = -1;
    queue[tail++] = start;

    while (head < tail) {
        int now = queue[head++];
        order[count++] = now;

        int r = now / cols;
        int c = now - r * cols;

        int k = 0;
        while (k < 4) {
            int nr = r, nc = c;
            if (k == 0) nr = r - 1;
            else if (k == 1) nr = r + 1;
            else if (k == 2) nc = c - 1;
            else nc = c + 1;

            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                int nid = nr * cols + nc;
                if (grid[nid] != 0 && parent[nid] == -2) {
                    parent[nid] = now;
                    queue[tail++] = nid;
                }
            }
            ++k;
        }
    }

    i = 0;
    while (i < count) {
        subtree[order[i]] = 1;
        ++i;
    }

    i = count - 1;
    while (i > 0) {
        int node = order[i];
        int p = parent[node];
        if (p >= 0) subtree[p] += subtree[node];
        --i;
    }

    int found = 0;
    i = 0;
    while (i < count) {
        int node = order[i];
        int max_part = count - subtree[node];

        int j = 0;
        while (j < count) {
            int child = order[j];
            if (parent[child] == node && subtree[child] > max_part) {
                max_part = subtree[child];
            }
            ++j;
        }

        if (max_part * 2 <= count) {
            if (found < 2) {
                int rr = node / cols;
                centroid_rows[found] = rr;
                centroid_cols[found] = node - rr * cols;
            }
            ++found;
        }
        ++i;
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_grid_component_centroids(const int *grid, int rows, int cols, int start_row, int start_col, int *parent, int *order, int *queue, int *subtree, int *centroid_rows, int *centroid_cols)
{
    if (!grid || !parent || !order || !queue || !subtree || !centroid_rows || !centroid_cols) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) return 0;

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v_parent = __riscv_vmv_v_x_i32m1(-2, vl);
        vint32m1_t v_subtree = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(parent + i), v_parent, vl);
        __riscv_vse32_v_i32m1((int32_t *)(subtree + i), v_subtree, vl);
        i += (int)vl;
    }

    int start = start_row * cols + start_col;
    if (grid[start] == 0) return 0;

    int head = 0, tail = 0, count = 0;
    parent[start] = -1;
    queue[tail++] = start;

    while (head < tail) {
        int now = queue[head++];
        order[count++] = now;

        int r = now / cols;
        int c = now - r * cols;

        int nr = r - 1;
        if (nr >= 0) {
            int nid = nr * cols + c;
            if (grid[nid] != 0 && parent[nid] == -2) {
                parent[nid] = now;
                queue[tail++] = nid;
            }
        }

        nr = r + 1;
        if (nr < rows) {
            int nid = nr * cols + c;
            if (grid[nid] != 0 && parent[nid] == -2) {
                parent[nid] = now;
                queue[tail++] = nid;
            }
        }

        int nc = c - 1;
        if (nc >= 0) {
            int nid = r * cols + nc;
            if (grid[nid] != 0 && parent[nid] == -2) {
                parent[nid] = now;
                queue[tail++] = nid;
            }
        }

        nc = c + 1;
        if (nc < cols) {
            int nid = r * cols + nc;
            if (grid[nid] != 0 && parent[nid] == -2) {
                parent[nid] = now;
                queue[tail++] = nid;
            }
        }
    }

    i = 0;
    while (i < count) {
        subtree[order[i]] = 1;
        ++i;
    }

    i = count - 1;
    while (i > 0) {
        int node = order[i];
        int p = parent[node];
        if (p >= 0) subtree[p] += subtree[node];
        --i;
    }

    int found = 0;
    i = 0;
    while (i < count) {
        int node = order[i];
        int max_part = count - subtree[node];

        int j = 0;
        while (j < count) {
            int child = order[j];
            if (parent[child] == node && subtree[child] > max_part) {
                max_part = subtree[child];
            }
            ++j;
        }

        if (max_part * 2 <= count) {
            if (found < 2) {
                int rr = node / cols;
                centroid_rows[found] = rr;
                centroid_cols[found] = node - rr * cols;
            }
            ++found;
        }
        ++i;
    }

    return found;
}
