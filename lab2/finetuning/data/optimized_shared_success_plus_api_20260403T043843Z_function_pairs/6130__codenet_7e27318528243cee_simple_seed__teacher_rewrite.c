/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6130
 * Dataset record id: teacher::codenet_7e27318528243cee_simple_seed::whitelist_strict_v1
 * sample_id: codenet_7e27318528243cee_simple_seed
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
int mark_used_by_min_distance(int v, const int *d, int *used) {
    int picked = 0;
    for (int step = 0; step < v; ++step) {
        int i = -1;
        for (int j = 0; j < v; ++j) {
            if (!used[j] && (i == -1 || d[i] > d[j])) {
                i = j;
            }
        }
        if (i == -1) {
            break;
        }
        used[i] = 1;
        ++picked;
    }
    return picked;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_used_by_min_distance(int v, const int *d, int *used)
{
    (void)d;

    if (v <= 0) {
        return 0;
    }

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)v);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl_acc);

    for (int i = 0; i < v; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(v - i));
        vint32m1_t vused = __riscv_vle32_v_i32m1((const int32_t *)(used + i), vl);

        vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vused, 0, vl);
        vcnt = __riscv_vadd_vx_i32m1_m(mzero, vcnt, 1, vl);

        vused = __riscv_vadd_vx_i32m1_m(mzero, vused, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(used + i), vused, vl);

        i += (int)vl;
    }

    int picked;
    {
        int32_t red_out[1];
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, (size_t)1);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vl_acc);
        __riscv_vse32_v_i32m1(red_out, vsum, (size_t)1);
        picked = (int)red_out[0];
    }
    return picked;
}
