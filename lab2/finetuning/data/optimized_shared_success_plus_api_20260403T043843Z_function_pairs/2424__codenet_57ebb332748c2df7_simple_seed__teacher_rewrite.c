/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2424
 * Dataset record id: teacher::codenet_57ebb332748c2df7_simple_seed::grounded_direct_v1
 * sample_id: codenet_57ebb332748c2df7_simple_seed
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
void update_dp2_from_p(const int *p, int size, int *dp2) {
    for (int i = 1; i <= size; ++i) {
        int m = p[i];
        int cand = dp2[i - 1] + 1;
        if ((m & 1) != 0 && dp2[i] > cand) {
            dp2[i] = cand;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp2_from_p(const int *p, int size, int *dp2)
{
    const int32_t *p32 = (const int32_t *)p;
    int32_t *dp32 = (int32_t *)dp2;

    int i = 1;
    while (i <= size) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i + 1));

        vint32m1_t vm = __riscv_vle32_v_i32m1(p32 + i, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1(dp32 + i, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vm, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        const int32_t prev = dp32[i - 1];
        for (size_t step = 0; step < vl; ++step) {
            vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vd, prev, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vd, vcand, vl);
            vd = __riscv_vmerge_vvm_i32m1(vd, vmin, modd, vl);
        }

        __riscv_vse32_v_i32m1(dp32 + i, vd, vl);
        i += (int)vl;
    }
}
