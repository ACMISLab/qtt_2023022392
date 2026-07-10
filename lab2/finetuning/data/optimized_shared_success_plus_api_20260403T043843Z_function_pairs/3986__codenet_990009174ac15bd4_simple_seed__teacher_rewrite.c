/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3986
 * Dataset record id: teacher::codenet_990009174ac15bd4_simple_seed::grounded_direct_v1
 * sample_id: codenet_990009174ac15bd4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int copy_backup_and_drain(int h, int w, const int *arr, int *arr_bk, int pending)
{
    int n, m;
    for (n = 0; n < h; ++n)
        for (m = 0; m < w; ++m)
            arr_bk[n * w + m] = arr[n * w + m];
    while (pending > 0)
        --pending;
    return pending;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int copy_backup_and_drain(int h, int w, const int *arr, int *arr_bk, int pending)
{
    if (h > 0 && w > 0) {
        size_t total = (size_t)h * (size_t)w;
        const int32_t *src = (const int32_t *)arr;
        int32_t *dst = (int32_t *)arr_bk;

        while (total > 0) {
            size_t vl = __riscv_vsetvl_e32m8(total);
            vint32m8_t v = __riscv_vle32_v_i32m8(src, vl);
            __riscv_vse32_v_i32m8(dst, v, vl);
            src += vl;
            dst += vl;
            total -= vl;
        }
    }

    if (pending > 0)
        pending = 0;
    return pending;
}
