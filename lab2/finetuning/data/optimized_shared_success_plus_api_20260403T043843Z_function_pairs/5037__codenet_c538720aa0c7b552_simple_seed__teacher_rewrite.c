/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5037
 * Dataset record id: teacher::codenet_c538720aa0c7b552_simple_seed::grounded_direct_v1
 * sample_id: codenet_c538720aa0c7b552_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_char_in_grid(const char *in, int rows, int cols, char g) {
    int total = rows * cols;
    for (int idx = 0; idx < total; ++idx) {
        if (in[idx] == g) {
            return idx;
        }
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_char_in_grid(const char *in, int rows, int cols, char g)
{
    int total = rows * cols;
    if (total <= 0) {
        return -1;
    }

    const unsigned char *p = (const unsigned char *)in;
    const unsigned char target = (unsigned char)g;
    size_t n = (size_t)total;

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e8m8(n - idx);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p + idx, vl);
        vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, target, vl);
        long pos = __riscv_vfirst_m_b1(m, vl);
        if (pos >= 0) {
            return (int)(idx + (size_t)pos);
        }
        idx += vl;
    }

    return -1;
}
