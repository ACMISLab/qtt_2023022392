/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6391
 * Dataset record id: teacher::codenet_a8625f1c1346f5df_simple_seed::skeleton_first_v1
 * sample_id: codenet_a8625f1c1346f5df_simple_seed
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
char *sub_string(char *restrict a, const char *restrict b, char *restrict res, int n) {
    if (n <= 0) {
        if (n == 0) {
            res[0] = '\0';
        }
        return res;
    }

    for (int i = n - 1; i > 0; --i) {
        int da = a[i] - '0';
        int db = b[i] - '0';
        int diff = da - db;
        int borrow = diff < 0;
        res[i] = (char)(diff + (borrow ? 10 : 0) + '0');
        a[i - 1] = (char)(a[i - 1] - borrow);
    }

    {
        int diff0 = (a[0] - '0') - (b[0] - '0');
        res[0] = (char)(diff0 + (diff0 < 0 ? 10 : 0) + '0');
    }

    res[n] = '\0';
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *sub_string(char *restrict a, const char *restrict b, char *restrict res, int n)
{
    if (n <= 0) {
        if (n == 0) {
            res[0] = '\0';
        }
        return res;
    }

    int32_t da[n];
    int32_t db[n];
    int32_t diff[n];

    for (int i = 0; i < n; ++i) {
        da[i] = (int32_t)((unsigned char)a[i] - (unsigned char)'0');
        db[i] = (int32_t)((unsigned char)b[i] - (unsigned char)'0');
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(da + i, vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1(db + i, vl);
        vint32m1_t vd = __riscv_vsub_vv_i32m1(va, vb, vl);
        __riscv_vse32_v_i32m1(diff + i, vd, vl);
        i += (int)vl;
    }

    int32_t borrow = 0;
    for (int i = n - 1; i > 0; --i) {
        int32_t d = diff[i] - borrow;
        int32_t brr = (int32_t)(((uint32_t)d) >> 31);
        d += brr * 10;
        res[i] = (char)(d + (int32_t)'0');
        a[i - 1] = (char)((int)a[i - 1] - (int)brr);
        borrow = brr;
    }

    {
        int32_t d0 = diff[0] - borrow;
        int32_t brr0 = (int32_t)(((uint32_t)d0) >> 31);
        d0 += brr0 * 10;
        res[0] = (char)(d0 + (int32_t)'0');
    }

    res[n] = '\0';
    return res;
}
