/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6441
 * Dataset record id: teacher::codenet_8772b5dcd49553f7_variant_b::spill_safe_v1
 * sample_id: codenet_8772b5dcd49553f7_variant_b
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
int grid_distance_relaxation(const int *cost_matrix, int rows, int cols,
                             int start_row, int start_col,
                             int *dist_matrix, int *frontier_a,
                             int *frontier_b, unsigned char *queued)
{
    if (!cost_matrix || !dist_matrix || !frontier_a || !frontier_b || !queued) {
        return 0;
    }
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    const int n = rows * cols;
    const int inf = 0x3f3f3f3f;
    int i = 0;
    while (i < n) {
        dist_matrix[i] = inf;
        queued[i] = 0;
        ++i;
    }

    const int start_idx = start_row * cols + start_col;
    dist_matrix[start_idx] = 0;
    frontier_a[0] = start_idx;
    int frontier_size = 1;
    int relaxations = 0;

    while (frontier_size > 0) {
        int next_size = 0;
        i = 0;

        while (i < frontier_size) {
            int v = frontier_a[i++];
            int r = v / cols;
            int c = v - r * cols;
            int base = dist_matrix[v];

            if (r > 0) {
                int u = (r - 1) * cols + c;
                int nd = base + *(cost_matrix + u);
                if (nd < dist_matrix[u]) {
                    dist_matrix[u] = nd;
                    ++relaxations;
                    if (!queued[u]) {
                        queued[u] = 1;
                        frontier_b[next_size++] = u;
                    }
                }
            }
            if (r + 1 < rows) {
                int u = (r + 1) * cols + c;
                int nd = base + *(cost_matrix + u);
                if (nd < dist_matrix[u]) {
                    dist_matrix[u] = nd;
                    ++relaxations;
                    if (!queued[u]) {
                        queued[u] = 1;
                        frontier_b[next_size++] = u;
                    }
                }
            }
            if (c > 0) {
                int u = r * cols + (c - 1);
                int nd = base + *(cost_matrix + u);
                if (nd < dist_matrix[u]) {
                    dist_matrix[u] = nd;
                    ++relaxations;
                    if (!queued[u]) {
                        queued[u] = 1;
                        frontier_b[next_size++] = u;
                    }
                }
            }
            if (c + 1 < cols) {
                int u = r * cols + (c + 1);
                int nd = base + *(cost_matrix + u);
                if (nd < dist_matrix[u]) {
                    dist_matrix[u] = nd;
                    ++relaxations;
                    if (!queued[u]) {
                        queued[u] = 1;
                        frontier_b[next_size++] = u;
                    }
                }
            }
        }

        i = 0;
        while (i < next_size) {
            int u = frontier_b[i];
            queued[u] = 0;
            frontier_a[i] = u;
            ++i;
        }
        frontier_size = next_size;
    }

    return relaxations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int grid_distance_relaxation(const int *cost_matrix, int rows, int cols, int start_row, int start_col, int *dist_matrix, int *frontier_a, int *frontier_b, unsigned char *queued)
{
    if (!cost_matrix || !dist_matrix || !frontier_a || !frontier_b || !queued) {
        return 0;
    }
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return 0;
    }

    const int n = rows * cols;
    const int inf = 0x3f3f3f3f;
    int i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);
        __riscv_vse32_v_i32m1(dist_matrix + i, vinf, vl);
        for (unsigned long k = 0; k < vl; ++k) {
            queued[i + (int)k] = 0;
        }
        i += (int)vl;
    }

    const int start_idx = start_row * cols + start_col;
    dist_matrix[start_idx] = 0;
    frontier_a[0] = start_idx;
    int frontier_size = 1;
    int relaxations = 0;

    while (frontier_size > 0) {
        int next_size = 0;
        i = 0;

        while (i < frontier_size) {
            int v = frontier_a[i++];
            int r = v / cols;
            int c = v - r * cols;
            int base = dist_matrix[v];
            int u_idx[4];
            int u_cnt = 0;

            if (r > 0) {
                u_idx[u_cnt++] = v - cols;
            }
            if (r + 1 < rows) {
                u_idx[u_cnt++] = v + cols;
            }
            if (c > 0) {
                u_idx[u_cnt++] = v - 1;
            }
            if (c + 1 < cols) {
                u_idx[u_cnt++] = v + 1;
            }

            if (u_cnt) {
                unsigned long vl = (unsigned long)u_cnt;
                vint32m1_t u = __riscv_vle32_v_i32m1(u_idx, vl);
                vuint32m1_t u_u32 = __riscv_vreinterpret_v_i32m1_u32m1(u);
                vuint32m1_t off4 = __riscv_vsll_vx_u32m1(u_u32, 2, vl);

                vint32m1_t oldd = __riscv_vluxei32_v_i32m1((const int *)dist_matrix, off4, vl);
                vint32m1_t costv = __riscv_vluxei32_v_i32m1((const int *)cost_matrix, off4, vl);
                vint32m1_t nd = __riscv_vadd_vx_i32m1(costv, base, vl);
                vbool32_t upd_m = __riscv_vmslt_vv_i32m1_b32(nd, oldd, vl);

                __riscv_vsuxei32_v_i32m1_m(upd_m, dist_matrix, off4, nd, vl);

                unsigned long upd_cnt = __riscv_vcpop_m_b32(upd_m, vl);
                relaxations += (int)upd_cnt;

                if (upd_cnt) {
                    unsigned long vl2 = upd_cnt;
                    vint32m1_t u_upd = __riscv_vcompress_vm_i32m1(u, upd_m, vl);
                    vuint32m1_t u_upd_u32 = __riscv_vreinterpret_v_i32m1_u32m1(u_upd);
                    vuint8mf4_t qv = __riscv_vluxei32_v_u8mf4((const unsigned char *)queued, u_upd_u32, vl2);
                    vbool32_t enq_m = __riscv_vmseq_vx_u8mf4_b32(qv, 0, vl2);
                    unsigned long enq_cnt = __riscv_vcpop_m_b32(enq_m, vl2);

                    if (enq_cnt) {
                        unsigned long vl3 = enq_cnt;
                        vint32m1_t u_enq = __riscv_vcompress_vm_i32m1(u_upd, enq_m, vl2);
                        __riscv_vse32_v_i32m1(frontier_b + next_size, u_enq, vl3);
                        vuint32m1_t u_enq_u32 = __riscv_vreinterpret_v_i32m1_u32m1(u_enq);
                        vuint8mf4_t ones = __riscv_vmv_v_x_u8mf4(1, vl3);
                        __riscv_vsuxei32_v_u8mf4(queued, u_enq_u32, ones, vl3);
                        next_size += (int)enq_cnt;
                    }
                }
            }
        }

        i = 0;
        while (i < next_size) {
            int u = frontier_b[i];
            queued[u] = 0;
            ++i;
        }

        i = 0;
        while (i < next_size) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(next_size - i));
            vint32m1_t vu = __riscv_vle32_v_i32m1(frontier_b + i, vl);
            __riscv_vse32_v_i32m1(frontier_a + i, vu, vl);
            i += (int)vl;
        }

        frontier_size = next_size;
    }

    return relaxations;
}
