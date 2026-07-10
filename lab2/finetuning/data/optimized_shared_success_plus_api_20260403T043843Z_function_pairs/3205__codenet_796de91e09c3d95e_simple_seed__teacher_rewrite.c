/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3205
 * Dataset record id: teacher::codenet_796de91e09c3d95e_simple_seed::grounded_direct_v1
 * sample_id: codenet_796de91e09c3d95e_simple_seed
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
void seed_copy_mark(int h, int w, const char *arr, char *arr_bk, const int *k, const int *i) {
    int idx;
    int total = h * w;
    for (idx = 0; idx < total; ++idx) {
        arr_bk[idx] = arr[idx];
    }
    if (*k >= 0 && *k < h && *i >= 0 && *i < w) {
        arr_bk[(*k) * w + (*i)] = 'S';
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_copy_mark(int h, int w, const char *arr, char *arr_bk, const int *k, const int *i)
{
    int total = h * w;

    if (total > 0) {
        uintptr_t srcp = (uintptr_t)(const void *)arr;
        uintptr_t dstp = (uintptr_t)(void *)arr_bk;
        size_t utotal = (size_t)total;

        if (dstp < srcp + utotal && srcp < dstp + utotal) {
            for (int idx = 0; idx < total; ++idx) {
                arr_bk[idx] = arr[idx];
            }
        } else {
            size_t off = 0;
            while (off < utotal) {
                size_t vl = __riscv_vsetvl_e8m8(utotal - off);
                vuint8m8_t v = __riscv_vle8_v_u8m8((const uint8_t *)(const void *)(arr + off), vl);
                __riscv_vse8_v_u8m8((uint8_t *)(void *)(arr_bk + off), v, vl);
                off += vl;
            }
        }
    }

    if (*k >= 0 && *k < h && *i >= 0 && *i < w) {
        arr_bk[(*k) * w + (*i)] = 'S';
    }
}
