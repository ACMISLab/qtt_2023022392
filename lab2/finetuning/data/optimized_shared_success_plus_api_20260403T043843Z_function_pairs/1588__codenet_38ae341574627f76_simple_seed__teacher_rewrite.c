/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1588
 * Dataset record id: teacher::codenet_38ae341574627f76_simple_seed::grounded_direct_v1
 * sample_id: codenet_38ae341574627f76_simple_seed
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
int init_ans_and_find_num(const char *field, int *ans, int n, int num, int start_idx) {
    int g = -1;
    for (int i = 0; i < n; ++i) {
        ans[i] = 1000000000;
        if (field[i] == (char)(num + '0')) {
            g = i;
        }
    }
    ans[start_idx] = 0;
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_ans_and_find_num(const char *field, int *ans, int n, int num, int start_idx)
{
    int i = 0;
    const int32_t fill = 1000000000;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vfill = __riscv_vmv_v_x_i32m8(fill, vl);
        __riscv_vse32_v_i32m8((int32_t *)(ans + i), vfill, vl);
        i += (int)vl;
    }

    int g = -1;
    const uint8_t target = (uint8_t)((char)(num + '0'));
    int idx = n;
    const ptrdiff_t neg_stride = -(ptrdiff_t)1;

    while (idx > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)idx);
        idx -= (int)vl;

        const uint8_t *base = (const uint8_t *)(field + idx + (int)vl - 1);
        vuint8m8_t v = __riscv_vlse8_v_u8m8(base, neg_stride, vl);
        vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, target, vl);
        long pos = __riscv_vfirst_m_b1(m, vl);
        if (pos >= 0) {
            g = idx + (int)vl - 1 - (int)pos;
            break;
        }
    }

    ans[start_idx] = 0;
    return g;
}
