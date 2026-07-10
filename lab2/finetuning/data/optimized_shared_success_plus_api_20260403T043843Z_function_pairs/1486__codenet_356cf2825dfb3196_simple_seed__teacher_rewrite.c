/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1486
 * Dataset record id: teacher::codenet_356cf2825dfb3196_simple_seed::grounded_direct_v1
 * sample_id: codenet_356cf2825dfb3196_simple_seed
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
void simple_seed(int n, int L, char *restrict L_)
{
    long long x = (long long)n;
    int pos = 0;

    if (x < 0) {
        L_[pos++] = '-';
        x = -x;
    }

    long long div = 1;
    for (; x / div >= 10; div *= 10) {
    }

    for (; div > 0; div /= 10) {
        L_[pos++] = (char)('0' + (int)((x / div) % 10));
    }

    for (int i = pos; i < L; ++i) {
        L_[i] = '0';
    }

    L_[(L > pos) ? L : pos] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int n, int L, char *restrict L_)
{
    long long x = (long long)n;
    int pos = 0;

    if (x < 0) {
        L_[pos++] = '-';
        x = -x;
    }

    long long div = 1;
    for (; x / div >= 10; div *= 10) {
    }

    for (; div > 0; div /= 10) {
        L_[pos++] = (char)('0' + (int)((x / div) % 10));
    }

    if (pos < L) {
        char *dst = L_ + pos;
        size_t remaining = (size_t)(L - pos);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t v0 = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
            __riscv_vse8_v_u8m1((uint8_t *)dst, v0, vl);
            dst += (ptrdiff_t)vl;
            remaining -= vl;
        }
    }

    L_[(L > pos) ? L : pos] = '\0';
}
