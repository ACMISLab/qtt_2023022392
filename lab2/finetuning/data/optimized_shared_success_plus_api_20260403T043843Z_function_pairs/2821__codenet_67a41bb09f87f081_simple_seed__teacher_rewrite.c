/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2821
 * Dataset record id: teacher::codenet_67a41bb09f87f081_simple_seed::grounded_direct_v1
 * sample_id: codenet_67a41bb09f87f081_simple_seed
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
int encode_simple_seed(const char *str1, int n, const char *S) {
    int num1 = 0;
    int mode = 0;
    for (int i = 0; i < n; ++i) {
        if (str1[i] == '#') {
            mode = 1;
        } else if (mode == 0) {
            for (int j = 0, p = 1; j < 4; ++j, p *= 10) {
                if (S[j] == str1[i]) {
                    num1 += p;
                    break;
                }
            }
        } else {
            mode = 0;
        }
    }
    return num1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode_simple_seed(const char *str1, int n, const char *S)
{
    int num1 = 0;
    if (n <= 0) {
        return 0;
    }

    const unsigned char *p = (const unsigned char *)str1;
    const unsigned char s0 = (unsigned char)S[0];
    const unsigned char s1 = (unsigned char)S[1];
    const unsigned char s2 = (unsigned char)S[2];
    const unsigned char s3 = (unsigned char)S[3];

    {
        unsigned char c = p[0];
        if (c != (unsigned char)'#') {
            if (c == s0) num1 += 1;
            else if (c == s1) num1 += 10;
            else if (c == s2) num1 += 100;
            else if (c == s3) num1 += 1000;
        }
    }

    if (n == 1) {
        return num1;
    }

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
    vuint32m4_t vsum = __riscv_vmv_v_x_u32m4(0, vlmax);

    for (int i = 1; i < n;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vcur = __riscv_vle8_v_u8m1(p + i, vl);
        vuint8m1_t vprev = __riscv_vle8_v_u8m1(p + i - 1, vl);

        vbool8_t m_cur_not_hash = __riscv_vmsne_vx_u8m1_b8(vcur, (unsigned char)'#', vl);
        vbool8_t m_prev_not_hash = __riscv_vmsne_vx_u8m1_b8(vprev, (unsigned char)'#', vl);
        vbool8_t m_eligible = __riscv_vmand_mm_b8(m_cur_not_hash, m_prev_not_hash, vl);

        vbool8_t m0 = __riscv_vmand_mm_b8(__riscv_vmseq_vx_u8m1_b8(vcur, s0, vl), m_eligible, vl);
        vbool8_t remain = __riscv_vmand_mm_b8(m_eligible, __riscv_vmnot_m_b8(m0, vl), vl);

        vbool8_t m1 = __riscv_vmand_mm_b8(__riscv_vmseq_vx_u8m1_b8(vcur, s1, vl), remain, vl);
        remain = __riscv_vmand_mm_b8(remain, __riscv_vmnot_m_b8(m1, vl), vl);

        vbool8_t m2 = __riscv_vmand_mm_b8(__riscv_vmseq_vx_u8m1_b8(vcur, s2, vl), remain, vl);
        remain = __riscv_vmand_mm_b8(remain, __riscv_vmnot_m_b8(m2, vl), vl);

        vbool8_t m3 = __riscv_vmand_mm_b8(__riscv_vmseq_vx_u8m1_b8(vcur, s3, vl), remain, vl);

        vuint32m4_t vcontrib = __riscv_vmv_v_x_u32m4(0, vl);
        vcontrib = __riscv_vadd_vx_u32m4_m(m0, vcontrib, 1u, vl);
        vcontrib = __riscv_vadd_vx_u32m4_m(m1, vcontrib, 10u, vl);
        vcontrib = __riscv_vadd_vx_u32m4_m(m2, vcontrib, 100u, vl);
        vcontrib = __riscv_vadd_vx_u32m4_m(m3, vcontrib, 1000u, vl);

        vsum = __riscv_vadd_vv_u32m4(vsum, vcontrib, vl);
        i += (int)vl;
    }

    uint32_t sum_buf[vlmax];
    __riscv_vse32_v_u32m4(sum_buf, vsum, vlmax);

    unsigned long long total = (unsigned long long)(unsigned int)num1;
    for (size_t j = 0; j < vlmax; ++j) {
        total += (unsigned long long)sum_buf[j];
    }

    return (int)total;
}
