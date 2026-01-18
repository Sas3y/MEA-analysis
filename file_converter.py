import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

def convert_to_indexed_parquet(input_file, output_file):
    """
    Converts raw text data to the most optimized format:
    - Time is converted to an integer sample index (t / 0.050) and stored as int32.
    - Voltages are scaled by 100 and stored as int16.
    - The original time step and voltage scale are saved in the file's metadata.
    """
    print(f"Starting INDEXED conversion for {input_file} -> {output_file}")
    
    # --- Configuration ---
    TIME_STEP_MS = 0.050
    VOLTAGE_SCALE_FACTOR = 100.0
    CHUNK_SIZE = 2_000_000
    
    # --- Step 1: Read Headers ---
    column_names = []
    with open(input_file, 'r', encoding='latin-1') as f:
        for line in f:
            if line.strip().lower().startswith('t'):
                column_names = [name.strip() for name in line.strip().split('\t')]
                break
    
    if not column_names:
        raise ValueError("Could not find the header line starting with 't' in the input file.")
        
    header_lines_to_skip = 4

    # Dtype map for the initial, temporary read from text
    dtype_map = {col: np.float32 for col in column_names}
    dtype_map['t'] = np.float64
    
    # --- Step 2: Read, Process, and Write in Chunks ---
    chunk_iter = pd.read_csv(
        input_file, sep=r'\s+', skiprows=header_lines_to_skip, header=None,
        names=column_names, chunksize=CHUNK_SIZE, dtype=dtype_map,
        engine='c', encoding='latin-1'
    )

    parquet_writer = None

    for i, chunk in enumerate(chunk_iter):
        # --- Step 3: Convert to Integers ---
        time_as_index = (chunk['t'] / TIME_STEP_MS).round().astype(np.int32)
        scaled_voltages = (chunk.drop(columns=['t']) * VOLTAGE_SCALE_FACTOR).round().astype(np.int16)
        processed_chunk = pd.concat([time_as_index, scaled_voltages], axis=1)

        # --- Step 4: Write the integer chunk to the Parquet file ---
        table = pa.Table.from_pandas(processed_chunk, preserve_index=False)
        
        if i == 0:
            metadata = {
                'time_unit': 'sample_index',
                'time_step_ms': str(TIME_STEP_MS),
                'voltage_unit': 'hundredths_of_a_microvolt',
                'voltage_scale_factor': str(VOLTAGE_SCALE_FACTOR),
                'original_sampling_rate_hz': '20000'
            }
            # --- THE FIX IS HERE: using .items() ---
            custom_metadata = {k.encode(): v.encode() for k, v in metadata.items()}
            table = table.replace_schema_metadata(custom_metadata)
            
            parquet_writer = pq.ParquetWriter(output_file, table.schema, compression='zstd')
        
        parquet_writer.write_table(table)
        print(f"{input_file} -> {i+1} {'.'*i}")

    if parquet_writer:
        parquet_writer.close()
        
    print(f"Successfully created INDEXED Parquet file: {output_file}")

if __name__ == "__main__":
    #convert_to_indexed_parquet("1ctrl/Rest20min.txt", "1ctrlRest20.parquet")
    #convert_to_indexed_parquet("1ctrl/Glut10min.txt", "1ctrlGlut10.parquet")
    
    #convert_to_indexed_parquet("1dana24/Rest20min.txt", "1danaRest20.parquet")
    #convert_to_indexed_parquet("1dana24/Glut10min.txt", "1danaGlut10.parquet")
    
    #convert_to_indexed_parquet("1fax24/Rest20min.txt", "1faxRest20.parquet")
    #convert_to_indexed_parquet("1fax24/Glut10min.txt", "1faxGlut10.parquet")
    
    
    #convert_to_indexed_parquet("5ctrl/Rest20min.txt", "5ctrlRest20.parquet")
    #convert_to_indexed_parquet("5ctrl/Glut10min.txt", "5ctrlGlut10.parquet")
    
    #convert_to_indexed_parquet("5dana/Rest20min.txt", "5danaRest20.parquet")
    #convert_to_indexed_parquet("5dana/Glut10min.txt", "5danaGlut10.parquet")
    
    #convert_to_indexed_parquet("5fax/Rest20min.txt", "5faxRest20.parquet")
    #convert_to_indexed_parquet("5fax/Glut10min0001.txt", "5faxGlut10.parquet")
    
    
    convert_to_indexed_parquet("8dana/Settling0001.txt", "8danaSett20FIX.parquet")
    