/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6973
 * Dataset record id: teacher::codenet_9a5a624f0582e289_simple_seed::grounded_direct_v1
 * sample_id: codenet_9a5a624f0582e289_simple_seed
 * split: val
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
int replaceAll(char *s, int n, char from, char to){
    int replaced = 0;
    for (int i = 0; i < n; ++i) {
        char v = s[i];
        int hit = (v == from);
        s[i] = hit ? to : v;
        replaced += hit;
    }
    return replaced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int replaceAll(char *s, int n, char from, char to)
{
    if (n <= 0) {
        return 0;
    }

    const uint8_t from_u = (uint8_t)(unsigned char)from;
    const uint8_t to_u = (uint8_t)(unsigned char)to;

    int replaced = 0;
    size_t i = 0;
    const size_t nn = (size_t)n;

    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m1(nn - i);

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, from_u, vl);
        vuint8m1_t vout = __riscv_vmerge_vxm_u8m1(v, to_u, m, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(s + i), vout, vl);

        replaced += (int)__riscv_vcpop_m_b8(m, vl);
        i += vl;
    }

    return replaced;
}
