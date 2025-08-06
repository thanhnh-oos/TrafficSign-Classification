import tkinter as tk
from tkinter import filedialog
from tkinter import *
from PIL import ImageTk, Image

import numpy
#load the trained model to classify sign
from keras.models import load_model
model = load_model('my_model.keras')

#dictionary to label all traffic signs class.
classes = { 1:'Tốc độ tối đa (20km/h)',
            2:'Tốc độ tối đa (30km/h)',      
            3:'Tốc độ tối đa (50km/h)',       
            4:'Tốc độ tối đa (60km/h)',      
            5:'Tốc độ tối đa (70km/h)',    
            6:'Tốc độ tối đa (80km/h)',      
            7:'Hết giới hạn tốc độ (80km/h)',     
            8:'Tốc độ tối đa (100km/h)',    
            9:'Tốc độ tối đa (120km/h)',     
           10:'Cấm vượt',   
           11:'Cấm vượt xe trên 3,5 tấn',     
           12:'Quyền ưu tiên tại ngã tư',     
           13:'Đường ưu tiên',    
           14:'Giao nhau với đường ưu tiên',     
           15:'Dừng lại',       
           16:'Đường cấm',       
           17:'Cấm xe tải',       
           18:'Đường ngược chiều',       
           19:'Chú ý nguy hiểm',     
           20:'Chỗ ngoặt nguy hiểm bên trái',      
           21:'Chỗ ngoặt nguy hiểm bên phải',   
           22:'Nhiều chỗ ngoặt nguy hiểm',      
           23:'Đường lồi lõm',     
           24:'Đường trơn trượt',       
           25:'Đường bị thu hẹp',  
           26:'Công trường',    
           27:'Giao nhau có tín hiệu đèn',      
           28:'Đường người đi bộ cắt ngang',     
           29:'Trẻ em băng qua',     
           30:'Người đi xe đạp cắt ngang',       
           31:'Beware of ice/snow',
           32:'Thú rừng vượt qua đường',      
           33:'Hết tất cả các lệnh cầm',      
           34:'Các xe chỉ được rẽ trái',     
           35:'Các xe chỉ được rẽ phải',       
           36:'Các xe chỉ được đi thẳng',      
           37:'Các xe được đi thẳng, rẽ phải',      
           38:'Các xe được đi thẳng, rẽ trái',      
           39:'Hướng đi vòng chướng ngại vật bên phải',     
           40:'Hướng đi vòng chướng ngại vật bên trái',      
           41:'Nơi giao nhau chạy theo vòng xuyến',     
           42:'Hết cầm vượt',      
           43:'Hết cấm vượt xe tải' }
                 
#initialise GUI
top=tk.Tk()
top.geometry('800x600')
top.title('Nhận dạng biển báo giao thông ')
top.configure(background='#ffffff')

label=Label(top,background='#ffffff', font=('arial',15,'bold'))
sign_image = Label(top)

def classify(file_path):
    global label_packed
    image = Image.open(file_path)
    image = image.resize((30,30))
    image = numpy.expand_dims(image, axis=0)
    image = numpy.array(image)
    print(image.shape)
# predict classes
    pred_probabilities = model.predict(image)[0]
    pred = pred_probabilities.argmax(axis=-1)
    sign = classes[pred+1]
    print(sign)
    label.configure(foreground='red', text=sign)

   

def show_classify_button(file_path):
    classify_b = Button(
        top,
        text="Nhận dạng",
        command=lambda: classify(file_path),
        padx=20,
        pady=10,
        font=('arial', 12, 'bold'),
        background='white',
        foreground='black',
        borderwidth=2,
        relief='ridge'
    )
    classify_b.place(relx=0.75, rely=0.46)

def upload_image():
    try:
        file_path = filedialog.askopenfilename()
        uploaded = Image.open(file_path)
    
        uploaded = uploaded.resize((250, 250))
        im = ImageTk.PhotoImage(uploaded)

        sign_image.configure(image=im)
        sign_image.image = im
        label.configure(text='')
        show_classify_button(file_path)
    except Exception as e:
        print("Lỗi khi tải ảnh:", e)

upload = Button(
    top,
    text="Tải ảnh lên",
    command=upload_image,
    padx=20,  
    pady=10,  
    font=('arial', 12, 'bold'),
    background='white',
    foreground='black',
    borderwidth=2,
    relief='ridge'
)


upload.pack(side=BOTTOM,pady=50)
sign_image.pack(side=BOTTOM,expand=True)
label.pack(side=BOTTOM,expand=True)
heading = Label(top, text="Nhận dạng biển báo giao thông",pady=10, font=('arial',20,'bold'))
heading.configure(background='#ffffff',foreground='#364156')

heading1 = Label(top, text="Môn Học: Chuyên đề 2",pady=10, font=('arial',20,'bold'))
heading1.configure(background='#ffffff',foreground='#364156')



heading3 = Label(top, text="Nguyễn Hữu Thành MSSV: DTC2154802010575",pady=5, font=('arial',20,'bold'))
heading3.configure(background='#ffffff',foreground='#364156')

heading.pack()
heading1.pack()
#heading2.pack()
heading3.pack()
top.mainloop()
