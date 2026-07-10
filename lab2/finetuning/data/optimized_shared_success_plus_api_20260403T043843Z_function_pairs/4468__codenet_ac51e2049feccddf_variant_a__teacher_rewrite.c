/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4468
 * Dataset record id: teacher::codenet_ac51e2049feccddf_variant_a::grounded_direct_v1
 * sample_id: codenet_ac51e2049feccddf_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
int selective_topo_reduce(int n, const int *row_ptr, const int *col_idx, int *order) {
    if (n <= 0 || row_ptr == 0 || col_idx == 0 || order == 0) {
        return 0;
    }

    int indeg[n];
    unsigned char used[n];

    for (int i = 0; i < n; ++i) {
        indeg[i] = 0;
        used[i] = 0;
    }

    for (int u = 0; u < n; ++u) {
        for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int v = col_idx[e];
            if ((unsigned)v < (unsigned)n) {
                indeg[v] += 1;
            }
        }
    }

    int produced = 0;
    while (produced < n) {
        int pick = -1;
        int best_index = n;

        for (int i = 0; i < n; ++i) {
            if (!used[i] && indeg[i] == 0 && i < best_index) {
                best_index = i;
                pick = i;
            }
        }

        if (pick < 0) {
            break;
        }

        used[pick] = 1;
        order[produced++] = pick;

        for (int e = row_ptr[pick]; e < row_ptr[pick + 1]; ++e) {
            int v = col_idx[e];
            if ((unsigned)v < (unsigned)n && indeg[v] > 0) {
                indeg[v] -= 1;
            }
        }
    }

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_topo_reduce(int n, const int *row_ptr, const int *col_idx, int *order)
{
    if (n <= 0 || row_ptr == 0 || col_idx == 0 || order == 0) {
        return 0;
    }

    int indeg[n];
    int used[n];

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(indeg + i, vzero, vl);
        __riscv_vse32_v_i32m1(used + i, vzero, vl);
        i += (int)vl;
    }

    for (int u = 0; u < n; ++u) {
        for (int e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
            int v = col_idx[e];
            if ((unsigned)v < (unsigned)n) {
                indeg[v] += 1;
            }
        }
    }

    int produced = 0;
    while (produced < n) {
        int pick = -1;
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vdeg = __riscv_vle32_v_i32m1(indeg + i, vl);
            vint32m1_t vused = __riscv_vle32_v_i32m1(used + i, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdeg, vused, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsum, 0, vl);
            long pos = __riscv_vfirst_m_b32(m, vl);
            if (pos >= 0) {
                pick = i + (int)pos;
                break;
            }
            i += (int)vl;
        }

        if (pick < 0) {
            break;
        }

        used[pick] = 1;
        order[produced++] = pick;

        for (int e = row_ptr[pick]; e < row_ptr[pick + 1]; ++e) {
            int v = col_idx[e];
            if ((unsigned)v < (unsigned)n && indeg[v] > 0) {
                indeg[v] -= 1;
            }
        }
    }

    return produced;
}
