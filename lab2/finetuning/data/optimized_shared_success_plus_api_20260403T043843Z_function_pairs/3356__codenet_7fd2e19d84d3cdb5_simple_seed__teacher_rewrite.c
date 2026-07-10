/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3356
 * Dataset record id: teacher::codenet_7fd2e19d84d3cdb5_simple_seed::grounded_direct_v1
 * sample_id: codenet_7fd2e19d84d3cdb5_simple_seed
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
void pad_sort_decimal_chars(char *result, int len, int tamanho) {
    int c0=0,c1=0,c2=0,c3=0,c4=0,c5=0,c6=0,c7=0,c8=0,c9=0;
    for (int i = 0; i < tamanho; ++i) {
        char ch = i < len ? result[i] : '0';
        ch = (ch >= '0' && ch <= '9') ? ch : '0';
        c0 += ch == '0'; c1 += ch == '1'; c2 += ch == '2'; c3 += ch == '3'; c4 += ch == '4';
        c5 += ch == '5'; c6 += ch == '6'; c7 += ch == '7'; c8 += ch == '8'; c9 += ch == '9';
    }
    int p1=c0,p2=p1+c1,p3=p2+c2,p4=p3+c3,p5=p4+c4,p6=p5+c5,p7=p6+c6,p8=p7+c7,p9=p8+c8;
    for (int i = 0; i < tamanho; ++i) result[i] = i < p1 ? '0' : i < p2 ? '1' : i < p3 ? '2' : i < p4 ? '3' : i < p5 ? '4' : i < p6 ? '5' : i < p7 ? '6' : i < p8 ? '7' : i < p9 ? '8' : '9';
    result[tamanho] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pad_sort_decimal_chars(char *result, int len, int tamanho)
{
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0, c8 = 0, c9 = 0;

    int n = len;
    if (n > tamanho) n = tamanho;
    if (n < 0) n = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(result + i), vl);
        vuint8m1_t vsub = __riscv_vsub_vx_u8m1(v, (uint8_t)'0', vl);
        vbool8_t mdigit = __riscv_vmsltu_vx_u8m1_b8(vsub, (uint8_t)10u, vl);

        size_t digits = __riscv_vcpop_m_b8(mdigit, vl);
        size_t invalid = vl - digits;

        c0 += (int)(__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'0', vl), vl) + invalid);
        c1 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'1', vl), vl);
        c2 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'2', vl), vl);
        c3 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'3', vl), vl);
        c4 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'4', vl), vl);
        c5 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'5', vl), vl);
        c6 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'6', vl), vl);
        c7 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'7', vl), vl);
        c8 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'8', vl), vl);
        c9 += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'9', vl), vl);

        i += (int)vl;
    }

    if (tamanho > n) {
        c0 += tamanho - n;
    }

    int pos = 0;
    int counts[10] = { c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 };

    for (int d = 0; d < 10; ++d) {
        int end = pos + counts[d];
        unsigned char byte = (unsigned char)('0' + d);

        while (pos < end && (((uintptr_t)(result + pos)) & 3u) != 0u) {
            result[pos++] = (char)byte;
        }

        int remaining = end - pos;
        int nwords = remaining >> 2;
        if (nwords > 0) {
            uint32_t pattern = (uint32_t)byte * 0x01010101u;
            int w = 0;
            while (w < nwords) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(nwords - w));
                vint32m1_t vpat = __riscv_vmv_v_x_i32m1((int32_t)pattern, vl);
                __riscv_vse32_v_i32m1((int32_t *)(void *)(result + pos + (w << 2)), vpat, vl);
                w += (int)vl;
            }
            pos += nwords << 2;
        }

        while (pos < end) {
            result[pos++] = (char)byte;
        }
    }

    result[tamanho] = '\0';
}
