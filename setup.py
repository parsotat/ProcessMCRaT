from setuptools import setup

try:
    with open("README.rst", 'r') as f:
        long_description = f.read()
except FileNotFoundError:
    long_description = ''
    
with open('requirements.txt') as f:
    required = f.read().splitlines()

# get the version number from the _version file
with open("batanalysis/_version.py") as f:
    file_info = f.read().splitlines()
version = file_info[-1].split("=")[-1].split('"')[1]

setup(
   name= 'processmcrat', #'ProcessMCRaT',
   version=version,
   description='The ProcessMCRaT library is a python package that can be used to process the output of the MCRaT code.',
   license="MIT",
   long_description=long_description,
   author='Tyler Parsotan',
   author_email='tyler.parsotan@nasa.gov',
   url="https://github.com/parsotat/ProcessMCRaT",
   classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Astronomy',
   ],
   keywords='astronomy radiation-transfer hydrodynamics',
   packages=['processmcrat','processmcrat.test'],  #same as name
   install_requires=required,
   python_requires='>=3.9',
   data_files=[
        ('Data_files',['processmcrat/Data_files/Dataset_lundman_1.csv']),
        ('Data_files',['processmcrat/Data_files/Dataset_lundman_2.csv']),
        ('Data_files',['processmcrat/Data_files/lundman_p_4_thetaj_0.1.csv']),
        ('Data_files',['processmcrat/Data_files/GRB_list.dat']),
        ('Data_files',['processmcrat/Data_files/FERMI_BEST_GRB.dat']),
    ],
    include_package_data=True,
)
