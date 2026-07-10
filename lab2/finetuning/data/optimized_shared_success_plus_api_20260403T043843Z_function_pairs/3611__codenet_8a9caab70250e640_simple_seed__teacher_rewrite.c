/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3611
 * Dataset record id: teacher::codenet_8a9caab70250e640_simple_seed::grounded_direct_v1
 * sample_id: codenet_8a9caab70250e640_simple_seed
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
int simple_seed(const char *restrict buf, int *restrict info_index_out) {
    int info_index = 1;
    int length;
    for (length = 0; buf[length] != '\0'; ++length) {
    }
    if (info_index_out != 0) {
        *info_index_out = info_index;
    }
    return length;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *restrict buf, int *restrict info_index_out)
{
    int length = 0;
    const unsigned char *p = (const unsigned char *)buf;

    const size_t vl = __riscv_vsetvl_e8m1((size_t)-1);
    for (;;) {
        vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);
        vbool8_t mz = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
        long pos = __riscv_vfirst_m_b8(mz, vl);
        if (pos >= 0) {
            length += (int)pos;
            break;
        }
        p += vl;
        length += (int)vl;
    }

    if (info_index_out != 0) {
        *info_index_out = 1;
    }
    return length;
}
