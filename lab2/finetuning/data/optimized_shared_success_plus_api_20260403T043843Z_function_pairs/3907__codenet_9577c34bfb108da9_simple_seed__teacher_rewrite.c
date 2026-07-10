/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3907
 * Dataset record id: teacher::codenet_9577c34bfb108da9_simple_seed::grounded_direct_v1
 * sample_id: codenet_9577c34bfb108da9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void mark_smallest_unvisited(int m, const int *dis, int *vis)
{
    for (int step = 0; step < m; ++step) {
        int pos = -1;
        int min_val = 2147483647;
        for (int j = 0; j <= m; ++j) {
            if (vis[j] == 0 && dis[j] < min_val) {
                min_val = dis[j];
                pos = j;
            }
        }
        if (pos < 0) {
            break;
        }
        vis[pos] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_smallest_unvisited(int m, const int *dis, int *vis)
{
    for (int step = 0; step < m; ++step) {
        const int n = m + 1;
        const int32_t *d = (const int32_t *)dis;
        const int32_t *v = (const int32_t *)vis;

        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
        vint32m1_t vmin = vmax;

        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vvis = __riscv_vle32_v_i32m1(v + j, vl);
            vint32m1_t vdis = __riscv_vle32_v_i32m1(d + j, vl);
            vbool32_t unvisited = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
            vint32m1_t vdis_masked = __riscv_vmerge_vxm_i32m1(vdis, 2147483647, unvisited, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, vdis_masked, vl);
            j += (int)vl;
        }

        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmax, vlmax);
        int min_val = __riscv_vmv_x_s_i32m1_i32(vred);
        if (min_val == 2147483647) {
            break;
        }

        int pos = -1;
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vvis = __riscv_vle32_v_i32m1(v + j, vl);
            vint32m1_t vdis = __riscv_vle32_v_i32m1(d + j, vl);
            vbool32_t unvisited = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
            vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vdis, min_val, vl);
            vbool32_t m = __riscv_vmand_mm_b32(unvisited, eq, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                pos = j + (int)first;
                break;
            }
            j += (int)vl;
        }

        if (pos < 0) {
            break;
        }
        vis[pos] = 1;
    }
}
