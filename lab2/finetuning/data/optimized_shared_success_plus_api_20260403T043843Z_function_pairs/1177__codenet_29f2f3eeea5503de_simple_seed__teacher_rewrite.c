/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1177
 * Dataset record id: teacher::codenet_29f2f3eeea5503de_simple_seed::grounded_direct_v1
 * sample_id: codenet_29f2f3eeea5503de_simple_seed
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
int s(const char *str, int j) {
    int i = j;
    int depth = 0;
    int ans = -1;
    while (str[i] != '\0') {
        char c = str[i];
        depth += (c == '(');
        depth -= (c == ')');
        if (ans < 0 && depth == 0 && c == ')') {
            ans = i;
        }
        i++;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int s(const char *str, int j)
{
    int i = j;
    int depth = 0;

    int32_t delta_buf[64];

    while (str[i] != '\0') {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)64);
        size_t n = 0;

        for (; n < vlmax; ++n) {
            unsigned char c = (unsigned char)str[i + (int)n];
            if (c == 0)
                break;
            delta_buf[n] = (int32_t)((c == (unsigned char)'(') - (c == (unsigned char)')'));
        }

        if (n == 0)
            break;

        size_t vl = __riscv_vsetvl_e32m1(n);
        vint32m1_t vdelta = __riscv_vle32_v_i32m1(delta_buf, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vint32m1_t vprefix = vdelta;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vprefix, off, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vshift, vl);
        }

        vint32m1_t vdepth = __riscv_vadd_vx_i32m1(vprefix, depth, vl);
        vbool32_t mask_rp = __riscv_vmseq_vx_i32m1_b32(vdelta, -1, vl);
        vbool32_t mask_zero = __riscv_vmseq_vx_i32m1_b32(vdepth, 0, vl);
        vbool32_t mask_hit = __riscv_vmand_mm_b32(mask_rp, mask_zero, vl);
        long first = __riscv_vfirst_m_b32(mask_hit, vl);
        if (first >= 0) {
            return i + (int)first;
        }

        vint32m1_t vsumv = __riscv_vredsum_vs_i32m1_i32m1(vdelta, vzero, vl);
        int32_t block_delta = 0;
        __riscv_vse32_v_i32m1(&block_delta, vsumv, (size_t)1);
        depth += (int)block_delta;
        i += (int)n;
    }

    return -1;
}
