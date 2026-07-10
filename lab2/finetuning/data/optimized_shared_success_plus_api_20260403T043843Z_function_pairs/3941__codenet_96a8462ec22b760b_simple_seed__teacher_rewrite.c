/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3941
 * Dataset record id: teacher::codenet_96a8462ec22b760b_simple_seed::grounded_direct_v1
 * sample_id: codenet_96a8462ec22b760b_simple_seed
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
int isEnd(int n, const int *restrict d) {
    int counter = 0;
    for (int i = 0; i < n; ++i) {
        counter += (d[i] > 0) ? 1 : 0;
    }
    return counter == 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isEnd(int n, const int *restrict d) {
    if (n <= 0) return 0;

    size_t len = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    if (len < vl) vl = __riscv_vsetvl_e32m1(len);

    size_t i = 0;
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    for (; i + vl <= len; i += vl) {
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        vbool32_t mpos = __riscv_vmslt_vv_i32m1_b32(vzero, vd, vl);
        vint32m1_t vcnt = __riscv_vmerge_vvm_i32m1(vzero, vone, mpos, vl);
        vsum = __riscv_vwadd_wv_i64m2(vsum, vcnt, vl);
    }

    vint64m1_t red =
        __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
    int64_t lane0 = 0;
    __riscv_vse64_v_i64m1(&lane0, red, 1);
    long long counter = (long long)lane0;

    for (; i < len; ++i) counter += (d[i] > 0) ? 1 : 0;
    return counter == 1;
}
