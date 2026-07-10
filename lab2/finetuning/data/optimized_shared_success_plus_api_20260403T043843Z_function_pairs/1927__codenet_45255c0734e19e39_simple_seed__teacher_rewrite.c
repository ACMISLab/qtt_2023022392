/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1927
 * Dataset record id: teacher::codenet_45255c0734e19e39_simple_seed::grounded_direct_v1
 * sample_id: codenet_45255c0734e19e39_simple_seed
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
int min_f(const int *restrict num, int l) {
    int n = 0;
    for (int i = 0; i < l; ++i) {
        n += num[i];
        n *= 10;
    }
    return n / 10;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_f(const int *restrict num, int l)
{
    enum { CHUNK_MAX = 8 };
    static const int32_t weights[CHUNK_MAX] = {
        10000000, 1000000, 100000, 10000, 1000, 100, 10, 1,
    };
    static const int32_t pow10[CHUNK_MAX + 1] = {
        1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
    };

    int64_t res = 0;
    int i = 0;
    while (i < l) {
        int remaining = l - i;
        size_t req = (size_t)((remaining < CHUNK_MAX) ? remaining : CHUNK_MAX);
        size_t vl = __riscv_vsetvl_e32m1(req);

        const int32_t *wptr = weights + (CHUNK_MAX - (int)vl);
        vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)(num + i), vl);
        vint32m1_t vw = __riscv_vle32_v_i32m1(wptr, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vw, vl);
        vint32m1_t vsum =
            __riscv_vredsum_vs_i32m1_i32m1(vprod, __riscv_vmv_v_x_i32m1(0, vl), vl);
        int32_t chunk = __riscv_vmv_x_s_i32m1_i32(vsum);

        res = res * (int64_t)pow10[vl] + (int64_t)chunk;
        i += (int)vl;
    }

    return (int)res;
}
