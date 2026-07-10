/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2224
 * Dataset record id: teacher::codenet_509580716431a2dd_simple_seed::grounded_direct_v1
 * sample_id: codenet_509580716431a2dd_simple_seed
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
int build_number_from_marks(const int *restrict s, int l)
{
    int p = 1;
    int res = 0;
    int active = 1;

    for (int i = 0; i < l; ++i) {
        for (; active && p < 10 && s[p] == 0; ++p) {
        }
        active = active && (p < 10);
        res = active ? (res * 10 + p) : res;
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_number_from_marks(const int *restrict s, int l)
{
    if (l <= 0) {
        return 0;
    }

    int p = 1;
    while (p < 10 && s[p] == 0) {
        ++p;
    }
    if (p >= 10) {
        return 0;
    }

    static const int32_t pow10_table[10] = { 1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000 };
    static const int32_t weights9[9] = { 100000000, 10000000, 1000000, 100000, 10000, 1000, 100, 10, 1 };

    int64_t res = 0;
    int remaining = l;

    while (remaining > 0) {
        size_t req = (remaining > 9) ? (size_t)9 : (size_t)remaining;
        size_t vl = __riscv_vsetvl_e32m1(req);

        const int32_t *wbase = weights9 + (9 - (int)vl);
        vint32m1_t vw = __riscv_vle32_v_i32m1(wbase, vl);
        vint32m1_t vcontrib = __riscv_vmul_vx_i32m1(vw, (int32_t)p, vl);

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcontrib, vacc, vl);

        int32_t chunk = 0;
        size_t vl1 = __riscv_vsetvl_e32m1(1);
        __riscv_vse32_v_i32m1(&chunk, vred, vl1);

        res = res * (int64_t)pow10_table[(int)vl] + (int64_t)chunk;
        remaining -= (int)vl;
    }

    return (int)res;
}
