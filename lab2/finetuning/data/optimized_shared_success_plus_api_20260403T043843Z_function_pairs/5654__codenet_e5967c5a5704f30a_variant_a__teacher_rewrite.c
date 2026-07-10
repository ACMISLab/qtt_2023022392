/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5654
 * Dataset record id: teacher::codenet_e5967c5a5704f30a_variant_a::grounded_direct_v1
 * sample_id: codenet_e5967c5a5704f30a_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int relax_dense_graph_row(int n, const int *d, int row, int *dist) {
    int updates = 0;
    int src = dist[row];
    if (src < 0) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        int w = d[row * n + j];
        if (w < 0) {
            continue;
        }
        int candidate = src + w;
        if (dist[j] < 0 || candidate < dist[j]) {
            dist[j] = candidate;
            updates += 1;
        }
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_dense_graph_row(int n, const int *d, int row, int *dist)
{
    int src = dist[row];
    if (src < 0 || n <= 0) {
        return 0;
    }

    const int row_offset = row * n;
    const int32_t *dp = (const int32_t *)(d + row_offset);
    int32_t *distp = (int32_t *)dist;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int j = 0; j < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

        vint32m1_t vw = __riscv_vle32_v_i32m1(dp + j, vl);
        vbool32_t mw = __riscv_vmsge_vx_i32m1_b32(vw, 0, vl);

        vint32m1_t vdist = __riscv_vle32_v_i32m1(distp + j, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, (int32_t)src, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdist, 0, vl);
        vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcand, vdist, vl);
        vbool32_t mupd = __riscv_vmor_mm_b32(mneg, mlt, vl);
        mupd = __riscv_vmand_mm_b32(mupd, mw, vl);

        __riscv_vse32_v_i32m1_m(mupd, distp + j, vcand, vl);

        vuint32m1_t vinc = __riscv_vmv_v_x_u32m1(0, vl);
        vinc = __riscv_vmerge_vxm_u32m1(vinc, 1u, mupd, vl);
        vcount = __riscv_vadd_vv_u32m1(vcount, vinc, vl);

        j += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vres =
        __riscv_vredsum_vs_u32m1_u32m1(vcount, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vres);
}
