#include <stdint.h>
#include <stdio.h>
#include <string.h>

// ================= FPGA SYCL HEADERS =================
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/fpga_extensions.hpp>

// Forward-declare kernel ID (FPGA best practice)
class AESCTRKernelEncrypt;
class AESCTRKernelDecrypt;

#define N           1024
#define AES_BLOCK   16
#define AES_ROUNDS  10

// Parallelization parameters
#define PAR   4
#define BLOCK 16

// ------------------------------------------------------------
// AES SBOX (256 entries)
// ------------------------------------------------------------
static const uint8_t sbox[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};

// ------------------------------------------------------------
// GF(2^8) multiplication by x
// ------------------------------------------------------------
static inline uint8_t xtime(uint8_t x) {
    return (uint8_t)((x << 1) ^ ((x >> 7) * 0x1b));
}

// ------------------------------------------------------------
// SubBytes
// ------------------------------------------------------------
static inline void subbytes(uint8_t s[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i++)
        s[i] = sbox[s[i]];
}

// ------------------------------------------------------------
// ShiftRows
// ------------------------------------------------------------
static inline void shiftrows(uint8_t s[16]) {
    uint8_t tmp[16];
    tmp[0]=s[0];  tmp[1]=s[5];  tmp[2]=s[10]; tmp[3]=s[15];
    tmp[4]=s[4];  tmp[5]=s[9];  tmp[6]=s[14]; tmp[7]=s[3];
    tmp[8]=s[8];  tmp[9]=s[13]; tmp[10]=s[2]; tmp[11]=s[7];
    tmp[12]=s[12];tmp[13]=s[1]; tmp[14]=s[6];  tmp[15]=s[11];

    #pragma unroll
    for (int i = 0; i < 16; i++)
        s[i] = tmp[i];
}

// ------------------------------------------------------------
// MixColumns
// ------------------------------------------------------------
static inline void mixcolumns(uint8_t s[16]) {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        uint8_t a  = s[c*4+0];
        uint8_t b  = s[c*4+1];
        uint8_t c1 = s[c*4+2];
        uint8_t d  = s[c*4+3];

        uint8_t e = (uint8_t)(a ^ b ^ c1 ^ d);

        s[c*4+0] ^= (uint8_t)(e ^ xtime((uint8_t)(a ^ b)));
        s[c*4+1] ^= (uint8_t)(e ^ xtime((uint8_t)(b ^ c1)));
        s[c*4+2] ^= (uint8_t)(e ^ xtime((uint8_t)(c1 ^ d)));
        s[c*4+3] ^= (uint8_t)(e ^ xtime((uint8_t)(d ^ a)));
    }
}

// ------------------------------------------------------------
// AddRoundKey
// ------------------------------------------------------------
static inline void addroundkey(uint8_t s[16], const uint8_t key[16]) {
    #pragma unroll
    for (int i = 0; i < 16; i++)
        s[i] ^= key[i];
}

// ------------------------------------------------------------
// AES encryption (10 rounds, no key schedule—demo only)
// ------------------------------------------------------------
static void aes_encrypt(uint8_t block[16], const uint8_t key[16]) {
    addroundkey(block, key);

    // Pipelining across rounds is dependency-limited; keep byte-level unrolling
    for (int r = 0; r < AES_ROUNDS; r++) {
        subbytes(block);
        shiftrows(block);
        if (r != AES_ROUNDS - 1)
            mixcolumns(block);
        addroundkey(block, key);
    }
}

// ------------------------------------------------------------
// Add an unsigned value to a 128-bit counter (big-endian) with carry
// ctr[15] is the least-significant byte
// ------------------------------------------------------------
static inline void add_to_counter_be(uint8_t ctr[16], unsigned inc) {
    unsigned carry = inc;
    for (int i = 15; i >= 0; i--) {
        unsigned sum = (unsigned)ctr[i] + (carry & 0xFFu);
        ctr[i] = (uint8_t)sum;
        carry  = sum >> 8;
        if (!carry) break;
    }
}

// ------------------------------------------------------------
// CTR pipeline (scalar) – retained for tail processing and reference
// ------------------------------------------------------------
static void aes_ctr_pipeline(
    uint8_t *in,
    uint8_t *out,
    int size,
    const uint8_t key[16],
    uint8_t counter[16])
{
    uint8_t keystream[16];

    #pragma ii 1
    for (int i = 0; i < size; i += 16) {
        // stream = counter
        #pragma unroll
        for (int j = 0; j < 16; j++) keystream[j] = counter[j];

        aes_encrypt(keystream, key);

        #pragma unroll
        for (int j = 0; j < 16; j++)
            out[i + j] = (uint8_t)(in[i + j] ^ keystream[j]);

        // counter += 1
        add_to_counter_be(counter, 1u);
    }
}

// ------------------------------------------------------------
// CTR pipeline with PAR engines in parallel
// Each iteration processes PAR * BLOCK bytes
// ------------------------------------------------------------
void aes_ctr_parallel(
    uint8_t *in,
    uint8_t *out,
    int size,
    const uint8_t key[16],
    uint8_t counter[16])
{
    uint8_t stream[PAR][16];
    uint8_t ctr_local[PAR][16];

    // Initialize local copies of the base counter
    #pragma unroll
    for (int p = 0; p < PAR; p++) {
        #pragma unroll
        for (int j = 0; j < 16; j++)
            ctr_local[p][j] = counter[j];
        // Offset lane p by +p (big-endian)
        add_to_counter_be(ctr_local[p], (unsigned)p);
    }

    int i = 0;

    // Process full stripes of PAR blocks
    #pragma ii 1
    for (; i + PAR*BLOCK <= size; i += PAR*BLOCK) {

        // Prepare stream blocks from per-lane counters
        #pragma unroll
        for (int p = 0; p < PAR; p++) {
            #pragma unroll
            for (int j = 0; j < 16; j++)
                stream[p][j] = ctr_local[p][j];
        }

        // Run PAR AES engines in parallel
        #pragma unroll
        for (int p = 0; p < PAR; p++)
            aes_encrypt(stream[p], key);

        // XOR keystream with plaintext for PAR blocks
        #pragma unroll
        for (int p = 0; p < PAR; p++) {
            #pragma unroll
            for (int j = 0; j < 16; j++) {
                out[i + p*16 + j] = (uint8_t)(in[i + p*16 + j] ^ stream[p][j]);
            }
        }

        // Advance per-lane counters by PAR (so the next stripe is spaced correctly)
        #pragma unroll
        for (int p = 0; p < PAR; p++)
            add_to_counter_be(ctr_local[p], (unsigned)PAR);

        // Advance the global counter by PAR as well
        add_to_counter_be(counter, (unsigned)PAR);
    }

    // Tail handling (if size is not a multiple of PAR*BLOCK)
    for (; i < size; i += 16) {
        uint8_t ks[16];

        // ks = counter
        #pragma unroll
        for (int j = 0; j < 16; j++) ks[j] = counter[j];

        aes_encrypt(ks, key);

        // XOR this final block
        #pragma unroll
        for (int j = 0; j < 16 && (i + j) < size; j++)
            out[i + j] = (uint8_t)(in[i + j] ^ ks[j]);

        add_to_counter_be(counter, 1u);
    }
}

// // ------------------------------------------------------------
// // Test harness
// // ------------------------------------------------------------
// int main() {
//     uint8_t plaintext[N];
//     uint8_t ciphertext[N];
//     uint8_t decrypted[N];
//
//     uint8_t key[16] =
//     {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
//
//     uint8_t counter[16]  = {0};
//     uint8_t counter2[16] = {0};
//
//     // Initialize plaintext
//     for (int i = 0; i < N; i++)
//         plaintext[i] = (uint8_t)(i & 0xFF);
//
//     // Encrypt with PAR engines
//     aes_ctr_parallel(plaintext, ciphertext, N, key, counter);
//
//     // Decrypt (CTR is symmetric)
//     aes_ctr_parallel(ciphertext, decrypted, N, key, counter2);
//
//     // Check
//     int pass = 1;
//     for (int i = 0; i < N; i++) {
//         if (plaintext[i] != decrypted[i]) {
//             pass = 0;
//             break;
//         }
//     }
//
//     if (pass) printf("PASSED\n");
//     else      printf("FAILED\n");
//
//     return pass ? 0 : 1;
// }




// ------------- your AES code (unchanged) --------------
/*  >>> All your AES functions: sbox, xtime, subbytes,
 *   shiftrows, mixcolumns, addroundkey, aes_encrypt,
 *   add_to_counter_be, aes_ctr_pipeline, aes_ctr_parallel <<< */

// (For brevity, the AES code is not repeated here. Use exactly
// the same unmodified AES code you provided.)
// -------------------------------------------------------


// ===========================================================
// main() modified to execute aes_ctr_parallel inside FPGA
// single_task kernel
// ===========================================================
int main() {

    // -------------------------------------------------------
    // choose FPGA device: emulator by default
    // -------------------------------------------------------
    #if FPGA_SIMULATOR
    auto selector = sycl::ext::intel::fpga_simulator_selector_v;
    #elif FPGA_HARDWARE
    auto selector = sycl::ext::intel::fpga_selector_v;
    #else
    auto selector = sycl::ext::intel::fpga_emulator_selector_v;
    #endif

    sycl::queue q(selector);

    printf("Running on: %s\n",
           q.get_device()
           .get_info<sycl::info::device::name>()
           .c_str());

    // -------------------------------------------------------
    // Allocate USM shared memory for FPGA access
    // -------------------------------------------------------
    uint8_t *plaintext  = sycl::malloc_shared<uint8_t>(N, q);
    uint8_t *ciphertext = sycl::malloc_shared<uint8_t>(N, q);
    uint8_t *decrypted  = sycl::malloc_shared<uint8_t>(N, q);

    uint8_t *key     = sycl::malloc_shared<uint8_t>(16, q);
    uint8_t *counter = sycl::malloc_shared<uint8_t>(16, q);
    uint8_t *counter2 = sycl::malloc_shared<uint8_t>(16, q);

    // initialize
    for (int i = 0; i < N; i++)
        plaintext[i] = (uint8_t)(i & 0xFF);

    for (int i = 0; i < 16; i++) {
        key[i] = i;
        counter[i] = 0;
        counter2[i] = 0;
    }

    // -------------------------------------------------------
    // FPGA KERNEL #1 : Encrypt using aes_ctr_parallel
    // -------------------------------------------------------
    q.single_task<AESCTRKernelEncrypt>([=]() {
        aes_ctr_parallel(plaintext, ciphertext, N, key, counter);
    }).wait();

    // -------------------------------------------------------
    // FPGA KERNEL #2 : Decrypt (CTR mode is symmetric)
    // -------------------------------------------------------
    q.single_task<AESCTRKernelDecrypt>([=]() {
        aes_ctr_parallel(ciphertext, decrypted, N, key, counter2);
    }).wait();

    // -------------------------------------------------------
    // verify correctness
    // -------------------------------------------------------
    int pass = 1;
    for (int i = 0; i < N; i++) {
        if (plaintext[i] != decrypted[i]) {
            pass = 0;
            break;
        }
    }

    printf(pass ? "PASSED\n" : "FAILED\n");

    sycl::free(plaintext, q);
    sycl::free(ciphertext, q);
    sycl::free(decrypted, q);
    sycl::free(key, q);
    sycl::free(counter, q);
    sycl::free(counter2, q);

    return pass ? 0 : 1;
}
