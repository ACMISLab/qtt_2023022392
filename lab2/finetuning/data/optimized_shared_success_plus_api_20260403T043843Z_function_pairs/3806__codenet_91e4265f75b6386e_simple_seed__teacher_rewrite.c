/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3806
 * Dataset record id: teacher::codenet_91e4265f75b6386e_simple_seed::grounded_direct_v1
 * sample_id: codenet_91e4265f75b6386e_simple_seed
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
void setCard(int n, int turn, int p, int c, int *card) {
    int dst = turn & 1;
    int src = (turn + 1) & 1;
    for (int i = 0; i < n; ++i) {
        int j = (i * p + c) % n;
        card[dst * n + i] = card[src * n + j];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void setCard(int n, int turn, int p, int c, int *card)
{
    int dst = turn & 1;
    int src = (turn + 1) & 1;

    int *dst_base = card + dst * n;
    int *src_base = card + src * n;

    if (n <= 0) {
        return;
    }

    int cmod = c % n;
    if (cmod < 0) {
        cmod += n;
    }
    int pmod = p % n;
    if (pmod < 0) {
        pmod += n;
    }

    if (pmod == 0) {
        int j = cmod;
        int32_t val = (int32_t)src_base[j];

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vv = __riscv_vmv_v_x_i32m1(val, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_base + i), vv, vl);
            i += (int)vl;
        }
        return;
    }

    if (pmod == 1) {
        int shift = cmod;

        int first = n - shift;

        for (int i = 0; i < first; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(first - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src_base + shift + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_base + i), v, vl);
            i += (int)vl;
        }

        for (int i = 0; i < shift; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(shift - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src_base + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_base + first + i), v, vl);
            i += (int)vl;
        }
        return;
    }

    ptrdiff_t src_stride_bytes = (ptrdiff_t)pmod * (ptrdiff_t)sizeof(int32_t);
    int i = 0;
    int j = cmod;
    while (i < n) {
        int remain = n - i;
        int run = (n - 1 - j) / pmod + 1;
        if (run > remain) {
            run = remain;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)run);
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(src_base + j), src_stride_bytes, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst_base + i), v, vl);

        i += (int)vl;
        j += pmod * (int)vl;
        if (j >= n) {
            j -= n;
        }
    }
}
