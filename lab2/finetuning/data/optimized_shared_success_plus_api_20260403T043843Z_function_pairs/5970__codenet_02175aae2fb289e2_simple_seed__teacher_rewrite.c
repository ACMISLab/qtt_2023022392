/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5970
 * Dataset record id: teacher::codenet_02175aae2fb289e2_simple_seed::whitelist_strict_v1
 * sample_id: codenet_02175aae2fb289e2_simple_seed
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
char remap_char(char w, const char *table_in, const char *table_out, int n){
    char mapped = w;
    for(int i = 0; i < n; ++i){
        if(*(table_in + i) == w){
            mapped = *(table_out + i);
        }
    }
    return mapped;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char remap_char(char w, const char *table_in, const char *table_out, int n)
{
    if (n <= 0) {
        return w;
    }

    const int8_t target = (int8_t)w;
    const int8_t *in_p = (const int8_t *)table_in + (n - 1);
    const int8_t *out_p = (const int8_t *)table_out + (n - 1);
    size_t remaining = (size_t)n;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1(remaining);

        vint8m1_t vin = __riscv_vlse8_v_i8m1(in_p, (ptrdiff_t)-1, vl);
        vbool8_t m = __riscv_vmseq_vx_i8m1_b8(vin, target, vl);

        long idx = __riscv_vfirst_m_b8(m, vl);
        if (idx >= 0) {
            vint8m1_t vout = __riscv_vlse8_v_i8m1(out_p, (ptrdiff_t)-1, vl);
            vout = __riscv_vslidedown_vx_i8m1(vout, (size_t)idx, vl);
            return (char)__riscv_vmv_x_s_i8m1_i8(vout);
        }

        remaining -= vl;
        if (remaining == 0) {
            break;
        }

        in_p -= (ptrdiff_t)vl;
        out_p -= (ptrdiff_t)vl;
    }

    return w;
}
