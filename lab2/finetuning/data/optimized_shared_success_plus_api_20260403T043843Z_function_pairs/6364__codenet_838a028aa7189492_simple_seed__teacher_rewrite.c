/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6364
 * Dataset record id: teacher::codenet_838a028aa7189492_simple_seed::skeleton_first_v1
 * sample_id: codenet_838a028aa7189492_simple_seed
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
void sort(char *restrict val, int L, _Bool down) {
    for (int i = 0; i < L - 1; ++i) {
        for (int j = 0; j < L - i - 1; ++j) {
            char a = val[j];
            char b = val[j + 1];
            _Bool swap = down ? (a < b) : (a > b);
            val[j] = swap ? b : a;
            val[j + 1] = swap ? a : b;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort(char *restrict val, int L, _Bool down)
{
    if (L <= 1) return;

    int counts[256] = {0};
    for (int i = 0; i < L; ++i) counts[(unsigned char)val[i]] += 1;

    uint8_t *dst = (uint8_t *)(void *)val;
    size_t pos = 0;
    _Bool char_signed = ((char)-1 < 0);

    if (char_signed) {
        if (down) {
            for (int sv = 127; sv >= -128; --sv) {
                unsigned char u = (unsigned char)(signed char)sv;
                size_t cnt = (size_t)counts[(int)u];
                if (!cnt) continue;
                while (cnt) {
                    size_t vl = __riscv_vsetvl_e8m1(cnt);
                    vuint8m1_t v = __riscv_vmv_v_x_u8m1((uint8_t)u, vl);
                    __riscv_vse8_v_u8m1(dst + pos, v, vl);
                    pos += vl;
                    cnt -= vl;
                }
            }
        } else {
            for (int sv = -128; sv <= 127; ++sv) {
                unsigned char u = (unsigned char)(signed char)sv;
                size_t cnt = (size_t)counts[(int)u];
                if (!cnt) continue;
                while (cnt) {
                    size_t vl = __riscv_vsetvl_e8m1(cnt);
                    vuint8m1_t v = __riscv_vmv_v_x_u8m1((uint8_t)u, vl);
                    __riscv_vse8_v_u8m1(dst + pos, v, vl);
                    pos += vl;
                    cnt -= vl;
                }
            }
        }
    } else {
        if (down) {
            for (int uv = 255; uv >= 0; --uv) {
                unsigned char u = (unsigned char)uv;
                size_t cnt = (size_t)counts[uv];
                if (!cnt) continue;
                while (cnt) {
                    size_t vl = __riscv_vsetvl_e8m1(cnt);
                    vuint8m1_t v = __riscv_vmv_v_x_u8m1((uint8_t)u, vl);
                    __riscv_vse8_v_u8m1(dst + pos, v, vl);
                    pos += vl;
                    cnt -= vl;
                }
            }
        } else {
            for (int uv = 0; uv <= 255; ++uv) {
                unsigned char u = (unsigned char)uv;
                size_t cnt = (size_t)counts[uv];
                if (!cnt) continue;
                while (cnt) {
                    size_t vl = __riscv_vsetvl_e8m1(cnt);
                    vuint8m1_t v = __riscv_vmv_v_x_u8m1((uint8_t)u, vl);
                    __riscv_vse8_v_u8m1(dst + pos, v, vl);
                    pos += vl;
                    cnt -= vl;
                }
            }
        }
    }
}
