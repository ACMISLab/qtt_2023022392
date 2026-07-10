/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1055
 * Dataset record id: teacher::codenet_2558a5eff27b9be6_simple_seed::grounded_direct_v1
 * sample_id: codenet_2558a5eff27b9be6_simple_seed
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
char *sort_tmp_to_ans(char *restrict tmp, int n, char *restrict ans) {
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            char a = tmp[i];
            char b = tmp[j];
            int swap = a > b;
            tmp[i] = swap ? b : a;
            tmp[j] = swap ? a : b;
        }
    }
    for (int i = 0; i < n; ++i) {
        ans[i] = tmp[i];
    }
    ans[n] = '\0';
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * sort_tmp_to_ans(char *restrict tmp, int n, char *restrict ans)
{
    if (n > 1) {
        int counts[256];
        for (int k = 0; k < 256; ++k) counts[k] = 0;

        const int char_is_signed = ((char)-1 < 0);

        for (int i = 0; i < n; ++i) {
            char c = tmp[i];
            int key;
            if (char_is_signed) {
                key = (int)(signed char)c + 128;
            } else {
                key = (int)(unsigned char)c;
            }
            counts[key] += 1;
        }

        int pos = 0;
        for (int key = 0; key < 256; ++key) {
            int cnt = counts[key];
            if (cnt <= 0) continue;

            char value;
            if (char_is_signed) {
                value = (char)(key - 128);
            } else {
                value = (char)(unsigned char)key;
            }

            while (cnt > 0 && (((uintptr_t)(tmp + pos)) & 3u)) {
                tmp[pos++] = value;
                cnt--;
            }

            int word_count = cnt >> 2;
            int tail = cnt & 3;

            if (word_count > 0) {
                uint32_t b = (uint32_t)(unsigned char)value;
                uint32_t w = b | (b << 8);
                w |= (w << 16);
                int32_t w_i32 = (int32_t)w;

                int wpos = pos;
                while (word_count > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)word_count);
                    vint32m1_t vw = __riscv_vmv_v_x_i32m1(w_i32, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(tmp + wpos), vw, vl);
                    int step = (int)vl;
                    wpos += step * 4;
                    word_count -= step;
                }
                pos = wpos;
            }

            while (tail-- > 0) {
                tmp[pos++] = value;
            }
        }
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(tmp + i), vl);
        __riscv_vse8_v_u8m1((uint8_t *)(ans + i), v, vl);
        i += (int)vl;
    }

    ans[n] = '\0';
    return ans;
}
