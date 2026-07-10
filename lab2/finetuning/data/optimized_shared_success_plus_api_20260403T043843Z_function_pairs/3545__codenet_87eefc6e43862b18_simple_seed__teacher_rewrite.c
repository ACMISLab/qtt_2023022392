/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3545
 * Dataset record id: teacher::codenet_87eefc6e43862b18_simple_seed::grounded_direct_v1
 * sample_id: codenet_87eefc6e43862b18_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int solve(const int *restrict tx, const int *restrict ty, int s) {
    int maximum = 0;
    for (int i = 1; i < s; ++i) {
        const int tx_i = tx[i];
        const int ty_i = ty[i];
        for (int j = 1; j < s; ++j) {
            const int candidate = ty_i + ty[j];
            maximum = (tx_i + tx[j] == s && candidate > maximum) ? candidate : maximum;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *restrict tx, const int *restrict ty, int s)
{
    int maximum = 0;

    if (s <= 1) return 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(s - 1));
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 1; i < s; ++i) {
        const int32_t tx_i = (int32_t)tx[i];
        const int32_t ty_i = (int32_t)ty[i];

        vint32m1_t vbest = vzero;

        for (int j = 1; j < s; j += (int)vlmax) {
            size_t remaining = (size_t)s - (size_t)j;
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            vint32m1_t vtx = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(tx + j), vlmax);
            vint32m1_t vty = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(ty + j), vlmax);

            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vtx, tx_i, vlmax);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, (int32_t)s, vlmax);
            vbool32_t m = __riscv_vmand_mm_b32(meq, active, vlmax);

            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vty, ty_i, vlmax);
            vbest = __riscv_vmax_vv_i32m1_m(m, vbest, vcand, vlmax);
        }

        int max_i = __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(vbest, vzero, vlmax));
        if (max_i > maximum) {
            maximum = max_i;
        }
    }

    return maximum;
}
