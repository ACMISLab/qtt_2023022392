/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6350
 * Dataset record id: teacher::codenet_714d5ab47b609bf3_simple_seed::skeleton_first_v1
 * sample_id: codenet_714d5ab47b609bf3_simple_seed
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
int simple_seed(const int *src, int *dst, int n, int Y) {
    int ans = 0;
    for (int i = 0, y = Y + 1; i < n && y < 1000; ++i, ++y) {
        int add = (y % 3 == 0) ? 200 : 195;
        int v = src[i] + add;
        dst[i] = v;
        ans += v;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *src, int *dst, int n, int Y)
{
    int y0 = Y + 1;
    if (n <= 0 || y0 >= 1000) {
        return 0;
    }

    long long max_iter_ll = 1000LL - (long long)y0;
    if (max_iter_ll <= 0) {
        return 0;
    }

    int m = n;
    if (max_iter_ll < (long long)n) {
        m = (int)max_iter_ll;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vbool32_t mall = __riscv_vmseq_vx_i32m1_b32(vzero32, 0, vlmax);

    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < m) {
        size_t rem = (size_t)(m - i);
        size_t chunk = rem < vlmax ? rem : vlmax;
        vbool32_t mask = (chunk == vlmax) ? mall : __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);

        vint32m1_t vsrc = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(src + i), vlmax);
        vint64m2_t vw = __riscv_vsext_vf2_i64m2(vsrc, vlmax);
        vsum = __riscv_vadd_vv_i64m2(vsum, vw, vlmax);

        vint32m1_t vout = __riscv_vadd_vx_i32m1(vsrc, (int32_t)195, vlmax);
        __riscv_vse32_v_i32m1_m(mask, (int32_t *)(dst + i), vout, vlmax);

        i += (int)chunk;
    }

    int rem = y0 % 3;
    int offset;
    if (rem == 0) {
        offset = 0;
    } else if (rem > 0) {
        offset = 3 - rem;
    } else {
        offset = -rem;
    }

    long long sum_src = (long long)__riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax));

    long long count3 = 0;
    if (offset < m) {
        count3 = (long long)((m - offset + 2) / 3);

        int j = offset;
        ptrdiff_t stride = (ptrdiff_t)3 * (ptrdiff_t)sizeof(int);
        while (j < m) {
            size_t nelt = (size_t)((m - j + 2) / 3);
            size_t vl = __riscv_vsetvl_e32m1(nelt);
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(dst + j), stride, vl);
            v = __riscv_vadd_vx_i32m1(v, (int32_t)5, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(dst + j), stride, v, vl);
            j += (int)(vl * (size_t)3);
        }
    }

    long long ansll = sum_src + 195LL * (long long)m + 5LL * count3;
    return (int)ansll;
}
