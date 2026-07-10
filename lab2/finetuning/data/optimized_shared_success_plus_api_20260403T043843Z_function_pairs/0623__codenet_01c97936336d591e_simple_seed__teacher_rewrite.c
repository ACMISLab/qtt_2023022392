/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0623
 * Dataset record id: teacher::codenet_01c97936336d591e_simple_seed::grounded_direct_v1
 * sample_id: codenet_01c97936336d591e_simple_seed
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
int simple_seed_subset_max(const int *a, int H) {
    int ma = 0;
    for (int S = 0; S < (1 << H); S++) {
        int sum = 0;
        for (int i = 0; i < H; i++) {
            if ((S >> i) & 1) {
                sum += a[i];
            }
        }
        if (sum > ma) {
            ma = sum;
        }
    }
    return ma;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_subset_max(const int *a, int H)
{
    if (H <= 0) return 0;

    if (H >= 31) {
        int ma = 0;
        for (int i = 0; i < H; i++) {
            int ai = a[i];
            if (ai > 0) ma += ai;
        }
        return ma;
    }

    size_t total = (size_t)1u << (unsigned)H;
    int32_t sums[total];
    sums[0] = 0;

    size_t cur = 1;
    for (int i = 0; i < H; i++) {
        int32_t ai = (int32_t)a[i];
        size_t j = 0;
        while (j < cur) {
            size_t vl = __riscv_vsetvl_e32m4(cur - j);
            vint32m4_t v = __riscv_vle32_v_i32m4(&sums[j], vl);
            vint32m4_t v2 = __riscv_vadd_vx_i32m4(v, ai, vl);
            __riscv_vse32_v_i32m4(&sums[j + cur], v2, vl);
            j += vl;
        }
        cur <<= 1;
    }

    int32_t ma32 = 0;
    for (size_t k = 0; k < total; ) {
        size_t vl = __riscv_vsetvl_e32m1(total - k);
        vint32m1_t v = __riscv_vle32_v_i32m1(&sums[k], vl);
        vint32m1_t vmax_init = __riscv_vmv_v_x_i32m1(ma32, vl);
        vint32m1_t vmax_vec = __riscv_vredmax_vs_i32m1_i32m1(v, vmax_init, vl);
        ma32 = __riscv_vmv_x_s_i32m1_i32(vmax_vec);
        k += vl;
    }
    return (int)ma32;
}
