(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* Changed closures held in fields of blocks: the relation of the names
   that hold such blocks in the two runs of
   FlambdaReaperUnboxingRefinesClosuresSimProofs.v, and what the runs do
   with them.

   A block made of a closure of a set that changes its representation
   holds, in the second run, the closure of the new representation, so
   that a name that holds it holds different values in the two runs. Such
   a name is a carrier ([CV]): it has a shape, the list of the shapes of
   the fields of the block it holds, each [None] (the field is the same
   value in both runs) or [Some r] (the field holds closures of a set of
   representation [r], related by [crel_exact]); a field past the end of
   the list is the same value in both runs. A carrier is bound in both
   runs to blocks of the same tag and size whose fields are so related
   ([brel]); like a changed name, it is in [M] with no field and is not
   changed, so that it is not plain and the relation of
   FlambdaReaperUnboxingRefinesClosuresSimProofs.v ([env_rel_c]) asks
   nothing of it. [env_rel_f] is [env_rel_c] and the relation of the
   carriers ([car_rel]).

   A field of a block of a carrier is related as
   FlambdaReaperUnboxingRefinesClosuresFieldsProofs.vrel relates values
   ([frel_vrel], [brel_vrel]). What the runs do with carriers: the [Let]
   of a block made of plain and changed names binds a carrier of the
   shapes of its arguments ([let_block_step_f]); the [Let] of a load from
   a carrier binds a plain name if the field is of shape [None], a
   changed name of representation [r] if it is of shape [Some r]
   ([let_load_step_f]): the closure loaded is that of the representation
   of the changed name, as a call of it or a read of its slots needs; the
   [Let] of a carrier binds a carrier of the same shape
   ([let_alias_step_f]). A plain name or a changed name bound as before
   keeps the carriers related ([env_rel_f_bind], [env_rel_f_bind_changed],
   [env_rel_f_bind_fields]).

   A carrier may be given to a continuation whose parameter at that
   position is a carrier of the same shape: [KS] gives the shapes of the
   parameters of each continuation, [args_fit] says that arguments fit
   them, [params_fit] that parameters are of them. The values of the
   arguments are then related at the shapes ([eval_args_shapes]), are of
   the same kinds and subkinds in both runs ([shapes_kinds],
   [shapes_subkinds]), and binding them to parameters of the shapes keeps
   the environments related ([bind_params_shapes]); where no parameter of
   a continuation is a carrier, the values are the same
   ([shapes_none_same]): the arguments of an exit, whose shapes are all
   [None], are the same values in both runs, so that no closure of a set
   that changes (whose function slot the change renames) is observed.

   The relation of the rebuilds with carriers ([rv], [related_v]) is the
   relation of FlambdaReaperUnboxingRefinesClosuresSimProofs.v ([rr],
   [related]) with [env_rel_f] for [env_rel_c], and: three [Let]s of
   carriers ([rv_block], [rv_load_held], [rv_alias_held]); a continuation
   given arguments that fit the shapes of its parameters ([rv_apply_cont],
   [rv_switch]), and a handler with parameters of them ([rv_let_cont],
   [rv_handlers_cons]); the frames related at the shapes of what they are
   given ([cont_rel_v]: a handler with parameters of them, any other frame
   given no carrier); a call returning to a continuation none of whose
   parameters is a carrier, and so raising; code none of whose parameters,
   nor its [my_closure], is a carrier and whose continuations are given
   none ([code_carriers_ok]); a name unboxed is not a carrier. The
   continuations some of whose parameters may be carriers ([DK]) are dead
   in the body of code and at the start of the run, where nothing binds
   them, so that a frame [Outer] is given no carrier. It is a simulation
   ([rv_refines_flow], [rv_refines]): the proof is that of [rr], the cases
   of carriers aside, which are the steps above, and an [Apply_cont],
   which applies its frame to values related at its shapes
   ([cont_answered]). With no carrier, [rr] relates what [rv] relates
   ([rr_rv]).

   FieldsExample of FlambdaReaperUnboxingRefinesClosuresFieldsSpec.v is
   an instance ([fields_example_rv]): its first rebuild and its rebuild are
   related by [rv], the blocks [x11] and [x12] and the parameter [x21] of
   the handler 20 being carriers of a closure of the set of [x60], [x13] the
   changed name loaded from [x21]; the rebuilt unit refines the first
   rebuild by [rv_refines].

   What is left for the statements: a fragment that allows a block to be
   made of changed names and checks the shapes, and the construction of
   [rv] by the rebuilds of its units. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaBindersSpec FlambdaMapSpec FlambdaMapProofs
  FlambdaValueSpec
  FlambdaPrimitiveSpec FlambdaPrimitiveProofs FlambdaSemanticsSpec
  FlambdaSubkindSpec FlambdaSubkindProofs
  FlambdaReaperGraphSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperUnboxing FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesClosuresSimProofs
  FlambdaReaperUnboxingRefinesClosuresFieldsProofs
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperFlowSpec
  FlambdaReaperCallingConventions FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesClosuresFieldsSpec.
From OxCamlFlambda2 Require Import FlambdaSemanticsProofs
  FlambdaReaperRebuildProofs.
From OxCamlFlambda2 Require FlambdaReaperPartialGroupsProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module PGP.
  Import FlambdaReaperPartialGroupsProofs.
  Abbreviation pa_bound := pa_bound (only parsing).
  Abbreviation cont_rem_ok := cont_rem_ok (only parsing).
  Abbreviation closure_called := closure_called (only parsing).
  Abbreviation shape_over_ok := shape_over_ok (only parsing).
  Abbreviation step_rem_ok := step_rem_ok (only parsing).
  Abbreviation step_rem_ok_total := step_rem_ok_total (only parsing).
  Abbreviation pa_inv_run := pa_inv_run (only parsing).
  Abbreviation pa_inv_initial := pa_inv_initial (only parsing).
  Abbreviation pa_ok_partial := pa_ok_partial (only parsing).
  Abbreviation env_pa_ok_of := env_pa_ok_of (only parsing).
End PGP.
Module CSP.
  Import FlambdaReaperUnboxingRefinesCallsSimProofs.
  Abbreviation env_rel2 := env_rel2 (only parsing).
  Abbreviation plain2 := plain2 (only parsing).
  Abbreviation pshape := pshape (only parsing).
  Abbreviation params_rel2 := params_rel2 (only parsing).
  Abbreviation vrel := vrel (only parsing).
  Abbreviation bind_vrel := bind_vrel (only parsing).
  Abbreviation bind_params_other := bind_params_other (only parsing).
  Abbreviation shape_kinds := shape_kinds (only parsing).
  Abbreviation vrel_shape_kinds := vrel_shape_kinds (only parsing).
  Abbreviation sks_follow2_statics := sks_follow2_statics (only parsing).
  Abbreviation vrel_fits := vrel_fits (only parsing).
  Abbreviation args_vrel := args_vrel (only parsing).
  Abbreviation closure_one_no_over := closure_one_no_over (only parsing).
  Abbreviation known_arity_no_over := known_arity_no_over (only parsing).
  Abbreviation Psh_plain := Psh_plain (only parsing).
End CSP.

(* ======================================================================== *)
(* The relation of the values of carriers                                   *)
(* ======================================================================== *)

(* A field of a block of a carrier, in the two runs, at its shape. *)
Definition frel (o : option closure_repr) (v v' : value) : Prop :=
  match o with
  | None => v = v'
  | Some r => crel_exact r v v'
  end.

(* The blocks of a carrier of shape [shs] in the two runs: of the same tag
   and size, the field at [n] related at the shape at [n], the same past
   the end of [shs]. *)
Definition brel (shs : list (option closure_repr)) (v v' : value) : Prop :=
  ∃ (tag : Z) (fs fs' : list value),
    v = Value_block tag fs ∧ v' = Value_block tag fs'
    ∧ length fs = length fs'
    ∧ ∀ (n : nat) (a a' : value),
        nth_error fs n = Some a -> nth_error fs' n = Some a' ->
        frel (nth n shs None) a a'.

(* Shapes that relate the same blocks. *)
Definition shapes_eq (shs shs' : list (option closure_repr)) : Prop :=
  ∀ n : nat, nth n shs None = nth n shs' None.

Lemma frel_vrel (o : option closure_repr) (v v' : value) :
  frel o v v' -> vrel (fun _ => True) v v'.
Proof.
  destruct o as [r | ]; cbn [frel]; intros H.
  - apply vrel_unfold. right. left. exists r. split; [ exact I | exact H ].
  - subst v'. apply vrel_refl.
Qed.

Lemma values_related_of_nth (R : value -> value -> Prop) :
  ∀ fs fs' : list value,
    length fs = length fs' ->
    (∀ (n : nat) (a a' : value),
       nth_error fs n = Some a -> nth_error fs' n = Some a' -> R a a') ->
    values_related R fs fs'.
Proof.
  induction fs as [ | a fs IH]; intros [ | a' fs'] Hlen Hn;
    try discriminate Hlen; [ exact I | ].
  split; [ exact (Hn 0 a a' eq_refl eq_refl) | ].
  apply IH; [ injection Hlen as Hlen; exact Hlen | ].
  intros n b b' Hb Hb'. exact (Hn (S n) b b' Hb Hb').
Qed.

Lemma brel_vrel (shs : list (option closure_repr)) (v v' : value) :
  brel shs v v' -> vrel (fun _ => True) v v'.
Proof.
  intros (tag & fs & fs' & -> & -> & Hlen & Hn).
  apply vrel_unfold. right. right. split; [ reflexivity | ].
  apply values_related_of_nth; [ exact Hlen | ].
  intros n a a' Ha Ha'. exact (frel_vrel _ a a' (Hn n a a' Ha Ha')).
Qed.

Lemma brel_shapes_eq (shs shs' : list (option closure_repr)) (v v' : value) :
  shapes_eq shs shs' -> brel shs v v' -> brel shs' v v'.
Proof.
  intros Heq (tag & fs & fs' & -> & -> & Hlen & Hn).
  exists tag, fs, fs'. split; [ reflexivity | split; [ reflexivity | ] ].
  split; [ exact Hlen | ]. intros n a a' Ha Ha'. rewrite <- (Heq n).
  exact (Hn n a a' Ha Ha').
Qed.

Lemma frel_kind (o : option closure_repr) (v v' : value) :
  frel o v v' -> kind_of_value v = kind_of_value v'.
Proof. intros H. exact (vrel_kind _ v v' (frel_vrel o v v' H)). Qed.

Lemma frel_tagged (o : option closure_repr) (v v' : value) :
  frel o v v' -> is_tagged_immediate v = is_tagged_immediate v'.
Proof. intros H. exact (vrel_tagged _ v v' (frel_vrel o v v' H)). Qed.

Lemma frel_bound (S : static_env) (o : option closure_repr) (v v' : value) :
  frel o v v' -> bound_if_symbol S v = bound_if_symbol S v'.
Proof. intros H. exact (vrel_bound _ S v v' (frel_vrel o v v' H)). Qed.

(* A load from the blocks of a carrier: the fields at the same index,
   related at the shape there, or nothing in either. *)
Lemma brel_load (S : static_env) (kind : block_access_kind) (field : Z)
    (shs : list (option closure_repr)) (v v' a : value) :
  brel shs v v' -> eval_block_load S kind field v = Some a ->
  ∃ a' : value,
    eval_block_load S kind field v' = Some a'
    ∧ frel (nth (Z.to_nat field) shs None) a a'.
Proof.
  intros (tag & fs & fs' & -> & -> & Hlen & Hn) H.
  destruct kind as [t size fk]. unfold eval_block_load in H |- *.
  cbn [block_of] in H |- *. rewrite <- Hlen.
  destruct (known_is t tag && known_is size (Z.of_nat (length fs))
            && (0 <=? field)%Z);
    [ | discriminate H ].
  destruct (nth_error fs (Z.to_nat field)) as [b | ] eqn:Hb;
    [ | discriminate H ].
  destruct (nth_error fs' (Z.to_nat field)) as [b' | ] eqn:Hb'.
  2: { exfalso. apply nth_error_None in Hb'.
       assert (Hlt : Z.to_nat field < length fs)
         by (apply nth_error_Some; rewrite Hb; discriminate).
       lia. }
  pose proof (Hn _ b b' Hb Hb') as Hf.
  cbv beta iota in H |- *.
  rewrite <- (frel_kind _ b b' Hf), <- (frel_tagged _ b b' Hf).
  destruct (match fk with
            | Any_value => kind_eqb (kind_of_value b) Value
            | Immediate => is_tagged_immediate b
            end);
    [ | discriminate H ].
  injection H as <-. exists b'. split; [ reflexivity | exact Hf ].
Qed.

(* A block made of values related at their shapes. *)
Lemma make_block_brel (S : static_env) (tag : Z)
    (shs : list (option closure_repr)) (vs vs' : list value) (w : value) :
  length vs = length vs' ->
  (∀ (n : nat) (a a' : value),
     nth_error vs n = Some a -> nth_error vs' n = Some a' ->
     frel (nth n shs None) a a') ->
  eval_variadic_primitive S (Make_block (Block_kind_values tag)) vs
  = Some w ->
  ∃ w' : value,
    eval_variadic_primitive S (Make_block (Block_kind_values tag)) vs'
    = Some w'
    ∧ brel shs w w'.
Proof.
  intros Hlen Hn H. cbn [eval_variadic_primitive] in H |- *.
  assert (Hrel : values_related (fun a a' => vrel (fun _ => True) a a')
                   vs vs').
  { apply values_related_of_nth; [ exact Hlen | ].
    intros n a a' Ha Ha'. exact (frel_vrel _ a a' (Hn n a a' Ha Ha')). }
  assert (Hk : forallb (fun v => kind_eqb (kind_of_value v) Value) vs
               = forallb (fun v => kind_eqb (kind_of_value v) Value) vs'
               ∧ forallb (bound_if_symbol S) vs
                 = forallb (bound_if_symbol S) vs').
  { clear H Hn Hlen. revert vs' Hrel.
    induction vs as [ | v vs IH]; intros [ | v' vs'] Hrel;
      try (exfalso; exact Hrel); [ split; reflexivity | ].
    destruct Hrel as [Hv Hrel].
    destruct (IH vs' Hrel) as [Hk Hs]. cbn [forallb].
    rewrite (vrel_kind _ v v' Hv), (vrel_bound _ S v v' Hv), Hk, Hs.
    split; reflexivity. }
  destruct Hk as [Hk Hs]. rewrite <- Hk, <- Hs.
  destruct (forallb (fun v => kind_eqb (kind_of_value v) Value) vs
            && forallb (bound_if_symbol S) vs);
    [ | discriminate H ].
  injection H as <-. eexists. split; [ reflexivity | ].
  exists tag, vs, vs'. split; [ reflexivity | split; [ reflexivity | ] ].
  split; [ exact Hlen | exact Hn ].
Qed.

(* ======================================================================== *)
(* The environments                                                         *)
(* ======================================================================== *)

Section Carriers.

Variable M : list (node * unboxed_fields).
Variable CH : variable -> option closure_repr.
Hypothesis CH_M : ∀ (x : variable) (r : closure_repr),
  CH x = Some r -> fields_of M x = Some [].
Hypothesis CH_fresh : ∀ (x : variable) (r : closure_repr),
  CH x = Some r -> among x (field_variables M) = false.
(* The carriers and their shapes. *)
Variable CV : variable -> option (list (option closure_repr)).
Hypothesis CV_M : ∀ (x : variable) (shs : list (option closure_repr)),
  CV x = Some shs -> fields_of M x = Some [].
Hypothesis CV_fresh : ∀ (x : variable) (shs : list (option closure_repr)),
  CV x = Some shs -> among x (field_variables M) = false.
Hypothesis CV_CH : ∀ (x : variable) (shs : list (option closure_repr)),
  CV x = Some shs -> CH x = None.

Definition car_rel (vars vars' : env) : Prop :=
  ∀ (x : variable) (shs : list (option closure_repr)) (w : value),
    CV x = Some shs -> lookup x vars = Some w ->
    ∃ w' : value, lookup x vars' = Some w' ∧ brel shs w w'.

Definition env_rel_f (vars vars' : env) : Prop :=
  env_rel_c M CH vars vars' ∧ car_rel vars vars'.

Lemma plain_not_carrier (x : variable) :
  plain_variable M x = true -> CV x = None.
Proof.
  intros Hx. destruct (CV x) as [shs | ] eqn:E; [ | reflexivity ].
  exfalso. exact (plain_not_unboxed M x [] Hx (CV_M x shs E)).
Qed.

Lemma changed_not_carrier (x : variable) (r : closure_repr) :
  CH x = Some r -> CV x = None.
Proof.
  intros Hx. destruct (CV x) as [shs | ] eqn:E; [ | reflexivity ].
  rewrite (CV_CH x shs E) in Hx. discriminate Hx.
Qed.

Lemma car_rel_bind_other (vars vars' : env) (x : variable) (w w' : value) :
  car_rel vars vars' -> CV x = None ->
  car_rel ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Hcar Hx y shs w0 Hy Hl.
  assert (Hne : y <> x) by (intros ->; rewrite Hx in Hy; discriminate Hy).
  rewrite lookup_other in Hl |- * by exact Hne. exact (Hcar y shs w0 Hy Hl).
Qed.

Lemma car_rel_bind_carrier (vars vars' : env) (x : variable)
    (shs : list (option closure_repr)) (w w' : value) :
  car_rel vars vars' -> CV x = Some shs -> brel shs w w' ->
  car_rel ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Hcar Hx Hb y shs0 w0 Hy Hl. destruct (Pos.eq_dec y x) as [-> | Hne].
  - rewrite lookup_head in Hl |- *. injection Hl as <-.
    rewrite Hx in Hy. injection Hy as <-. exists w'.
    split; [ reflexivity | exact Hb ].
  - rewrite lookup_other in Hl |- * by exact Hne.
    exact (Hcar y shs0 w0 Hy Hl).
Qed.

Lemma car_rel_empty : car_rel [] [].
Proof. intros x shs w _ Hl. discriminate Hl. Qed.

(* Binding a name in [M] with no field, not changed and not a variable of
   a field, to any values keeps [env_rel_c]. *)
Lemma env_rel_c_bind_nofield (vars vars' : env) (x : variable)
    (w w' : value) :
  env_rel_c M CH vars vars' -> fields_of M x = Some [] -> CH x = None ->
  among x (field_variables M) = false ->
  env_rel_c M CH ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros [[Hplain Hfs] Hch] HxM Hxc Hxf. split; [ split | ].
  - intros z Hz.
    assert (Hne : z <> x)
      by (intros ->; exact (plain_not_unboxed M x [] Hz HxM)).
    rewrite !lookup_other by exact Hne. exact (Hplain z Hz).
  - intros y fy w0 Hy Hl. destruct (Pos.eq_dec y x) as [-> | Hne].
    + rewrite HxM in Hy. injection Hy as <-. apply fields_hold_nil.
    + rewrite lookup_other in Hl by exact Hne.
      apply fields_hold_other; [ | exact (Hfs y fy w0 Hy Hl) ].
      intros p v k Hp ->.
      pose proof (field_variables_in M y fy x Hy
                    (upath_leaf_in fy p x k Hp)) as Hin.
      apply among_In in Hin. rewrite Hxf in Hin. discriminate Hin.
  - intros y r w0 Hy Hl.
    assert (Hne : y <> x) by (intros ->; rewrite Hxc in Hy; discriminate Hy).
    rewrite lookup_other in Hl |- * by exact Hne. exact (Hch y r w0 Hy Hl).
Qed.

Lemma env_rel_f_bind (vars vars' : env) (x : variable) (w : value) :
  env_rel_f vars vars' -> plain_variable M x = true ->
  env_rel_f ((x, w) :: vars) ((x, w) :: vars').
Proof.
  intros [Henv Hcar] Hx. split.
  - exact (env_rel_c_bind M CH CH_M vars vars' x w Henv Hx).
  - exact (car_rel_bind_other vars vars' x w w Hcar (plain_not_carrier x Hx)).
Qed.

Lemma env_rel_f_bind_changed (vars vars' : env) (x : variable)
    (r : closure_repr) (w w' : value) :
  env_rel_f vars vars' -> CH x = Some r -> crel_exact r w w' ->
  env_rel_f ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros [Henv Hcar] Hx Hc. split.
  - exact (env_rel_c_bind_changed M CH CH_M CH_fresh vars vars' x r w w' Henv
             Hx Hc).
  - exact (car_rel_bind_other vars vars' x w w' Hcar
             (changed_not_carrier x r Hx)).
Qed.

Lemma env_rel_f_bind_carrier (vars vars' : env) (x : variable)
    (shs : list (option closure_repr)) (w w' : value) :
  env_rel_f vars vars' -> CV x = Some shs -> brel shs w w' ->
  env_rel_f ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros [Henv Hcar] Hx Hb. split.
  - exact (env_rel_c_bind_nofield vars vars' x w w' Henv (CV_M x shs Hx)
             (CV_CH x shs Hx) (CV_fresh x shs Hx)).
  - exact (car_rel_bind_carrier vars vars' x shs w w' Hcar Hx Hb).
Qed.

(* The second run binds the variables of the fields of [x], an unboxed
   name, not a carrier, and nothing else; the first binds [x]. *)
Lemma env_rel_f_bind_fields (vars vars' vars1 : env) (x : variable)
    (fields : unboxed_fields) (w : value) :
  distinct (field_variables M) = true ->
  env_rel_f vars vars' -> fields_of M x = Some fields -> CH x = None ->
  CV x = None ->
  (∀ z : variable,
     z ∉ leaf_variables fields -> lookup z vars1 = lookup z vars') ->
  fields_hold vars1 fields w ->
  env_rel_f ((x, w) :: vars) vars1.
Proof.
  intros Hd [Henv Hcar] Hx Hxc Hxv Hother Hhold. split.
  - exact (env_rel_c_bind_fields M Hd CH CH_fresh vars vars' vars1 x fields w
             Henv Hx Hxc Hother Hhold).
  - intros y shs w0 Hy Hl.
    assert (Hne : y <> x) by (intros ->; rewrite Hxv in Hy; discriminate Hy).
    rewrite lookup_other in Hl by exact Hne.
    rewrite Hother; [ exact (Hcar y shs w0 Hy Hl) | ].
    intros Hin. pose proof (field_variables_in M x fields y Hx Hin) as Hfv.
    apply among_In in Hfv. rewrite (CV_fresh y shs Hy) in Hfv.
    discriminate Hfv.
Qed.

Lemma env_rel_f_empty : env_rel_f [] [].
Proof. split; [ exact (env_rel_c_empty M CH) | exact car_rel_empty ]. Qed.

Lemma bind_params_other_lookup (ps : list variable) :
  ∀ (vs : list value) (vars hv : env) (x : variable),
    bind_params ps vs vars = Some hv -> x ∉ ps -> lookup x hv = lookup x vars.
Proof.
  induction ps as [ | p ps IH]; intros [ | v vs] vars hv x Hb Hx;
    try discriminate Hb.
  - cbn [bind_params] in Hb. injection Hb as <-. reflexivity.
  - cbn [bind_params] in Hb.
    rewrite (IH vs _ hv x Hb (fun H => Hx (or_intror H))).
    rewrite lookup_other; [ reflexivity | ]. intros ->. apply Hx. left.
    reflexivity.
Qed.

(* The environment of code entered, none of whose parameters, nor its
   [my_closure], is a carrier, binds no carrier. *)
Lemma car_rel_code_env (ps : list variable) (vs : list value) (z : variable)
    (c1 : value) (hv hv' : env) :
  (∀ p : variable, p ∈ ps -> CV p = None) -> CV z = None ->
  bind_params ps vs [(z, c1)] = Some hv -> car_rel hv hv'.
Proof.
  intros Hps Hz Hb x shs w Hx Hl. exfalso.
  assert (Hxp : x ∉ ps)
    by (intros Hin; rewrite (Hps x Hin) in Hx; discriminate Hx).
  rewrite (bind_params_other_lookup ps vs _ hv x Hb Hxp) in Hl.
  rewrite lookup_other in Hl; [ discriminate Hl | ].
  intros ->. rewrite Hz in Hx. discriminate Hx.
Qed.


(* A plain simple gives the same value in both runs. *)
Lemma eval_plain_same (vars vars' : env) (s : simple) :
  env_rel_f vars vars' -> plain_simple M s = true ->
  eval_simple vars' s = eval_simple vars s.
Proof.
  intros [[[Hplain _] _] _] Hs.
  destruct s as [x | sym | c]; cbn [eval_simple plain_simple] in *;
    [ symmetry; exact (Hplain x Hs) | reflexivity | reflexivity ].
Qed.

(* A simple given to a field of shape [o] of a block of a carrier: plain
   at [None], a changed name of representation [r] at [Some r]. *)
Definition field_arg_ok (o : option closure_repr) (s : simple) : Prop :=
  match o with
  | None => plain_simple M s = true
  | Some r => ∃ y : variable, s = Var y ∧ CH y = Some r
  end.

(* Values related at the shapes [shs], field by field. *)
Definition fields_fit (shs : list (option closure_repr)) (vs vs' : list value)
    : Prop :=
  length vs = length vs'
  ∧ ∀ (n : nat) (a a' : value),
      nth_error vs n = Some a -> nth_error vs' n = Some a' ->
      frel (nth n shs None) a a'.

Lemma nth_tl {A : Type} (l : list A) (d : A) (n : nat) :
  nth (S n) l d = nth n (tl l) d.
Proof. destruct l; destruct n; reflexivity. Qed.

Lemma eval_field_args (vars vars' : env) :
  env_rel_f vars vars' ->
  ∀ (args : list simple) (shs : list (option closure_repr)) (vs : list value),
    (∀ (n : nat) (s : simple),
       nth_error args n = Some s -> field_arg_ok (nth n shs None) s) ->
    eval_simples vars args = Some vs ->
    ∃ vs' : list value,
      eval_simples vars' args = Some vs' ∧ fields_fit shs vs vs'.
Proof.
  intros Henv. induction args as [ | s args IH]; intros shs vs Hargs Hvs.
  - cbn [eval_simples] in Hvs. injection Hvs as <-.
    exists []. split; [ reflexivity | ].
    split; [ reflexivity | intros n a a' Ha; destruct n; discriminate Ha ].
  - cbn [eval_simples] in Hvs |- *.
    destruct (eval_simple vars s) as [v | ] eqn:Hv; [ | discriminate Hvs ].
    destruct (eval_simples vars args) as [vs0 | ] eqn:Hvs0;
      [ | discriminate Hvs ].
    injection Hvs as <-.
    destruct (IH (tl shs) vs0
                (fun n s0 Hs0 =>
                   eq_ind _ (fun o => field_arg_ok o s0)
                     (Hargs (S n) s0 Hs0) _ (nth_tl shs None n))
                eq_refl)
      as (vs0' & Hvs0' & Hlen & Hn).
    rewrite Hvs0'.
    assert (Hs : ∃ v', eval_simple vars' s = Some v'
                       ∧ frel (nth 0 shs None) v v').
    { pose proof (Hargs 0 s eq_refl) as Hok.
      destruct (nth 0 shs None) as [r | ]; cbn [field_arg_ok frel] in Hok |- *.
      - destruct Hok as (y & -> & Hy). cbn [eval_simple] in Hv |- *.
        exact (proj2 (proj1 Henv) y r v Hy Hv).
      - exists v. split; [ rewrite (eval_plain_same vars vars' s Henv Hok);
                          exact Hv | reflexivity ]. }
    destruct Hs as (v' & -> & Hvv).
    exists (v' :: vs0'). split; [ reflexivity | ].
    split; [ cbn [length]; rewrite Hlen; reflexivity | ].
    intros [ | n] a a' Ha Ha'; cbn [nth_error] in Ha, Ha'.
    + injection Ha as <-. injection Ha' as <-. exact Hvv.
    + rewrite nth_tl. exact (Hn n a a' Ha Ha').
Qed.

Lemma fields_fit_related (shs : list (option closure_repr))
    (vs vs' : list value) :
  fields_fit shs vs vs' ->
  values_related (vrel (fun _ => True)) vs vs'.
Proof.
  intros [Hlen Hn]. apply values_related_of_nth; [ exact Hlen | ].
  intros n a a' Ha Ha'. exact (frel_vrel _ a a' (Hn n a a' Ha Ha')).
Qed.

Lemma brel_kind (shs : list (option closure_repr)) (v v' : value) :
  brel shs v v' -> kind_of_value v = kind_of_value v'.
Proof. intros H. exact (vrel_kind _ v v' (brel_vrel shs v v' H)). Qed.

(* The [Let] of a block made of plain and changed names, bound to a
   carrier of the shapes of its arguments: a step of the first run is
   answered by one of the second, the environments related after. *)
Lemma let_block_step_f (S : static_env) (hp : heap) (rd : read_record)
    (x : variable) (kind : flambda_kind) (tag : Z) (args : list simple)
    (shs : list (option closure_repr)) (body body' : expr)
    (vars vars' : env) (conts conts' : cont_env) (s1 : state) :
  env_rel_f vars vars' -> CV x = Some shs ->
  (∀ (n : nat) (s : simple),
     nth_error args n = Some s -> field_arg_ok (nth n shs None) s) ->
  step
    (State
       (Let x kind (Prim (Variadic (Make_block (Block_kind_values tag))) args)
          body)
       vars conts S hp rd)
  = Step s1 ->
  ∃ w w' : value,
    s1 = State body ((x, w) :: vars) conts S hp rd
    ∧ step
        (State
           (Let x kind
              (Prim (Variadic (Make_block (Block_kind_values tag))) args)
              body')
           vars' conts' S hp rd)
      = Step (State body' ((x, w') :: vars') conts' S hp rd)
    ∧ env_rel_f ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Henv Hx Hargs Hstep.
  cbn [step exec_named] in Hstep |- *.
  destruct (eval_simples vars args) as [vs | ] eqn:Hvs;
    [ | discriminate Hstep ].
  destruct (eval_field_args vars vars' Henv args shs vs Hargs Hvs)
    as (vs' & Hvs' & Hfit).
  rewrite Hvs'. cbv beta iota in Hstep |- *.
  unfold exec_prim in Hstep |- *.
  rewrite <- (forallb_argument_bound_rel _ S hp vs vs'
                (fields_fit_related shs vs vs' Hfit)).
  destruct (forallb (argument_bound S hp) vs); [ | discriminate Hstep ].
  cbn [exec_bound_prim eval_prim] in Hstep |- *.
  destruct (eval_variadic_primitive S (Make_block (Block_kind_values tag))
              vs)
    as [w | ] eqn:Hw; [ | discriminate Hstep ].
  destruct (make_block_brel S tag shs vs vs' w (proj1 Hfit) (proj2 Hfit) Hw)
    as (w' & Hw' & Hb).
  rewrite Hw'. cbv beta iota in Hstep |- *.
  rewrite <- (brel_kind shs w w' Hb).
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate Hstep ].
  injection Hstep as <-.
  exists w, w'. split; [ reflexivity | split; [ reflexivity | ] ].
  exact (env_rel_f_bind_carrier vars vars' x shs w w' Henv Hx Hb).
Qed.

(* The [Let] of a load from a carrier: of a field of shape [None], a
   plain name bound to the same value in both runs; of shape [Some r], a
   changed name of representation [r]. *)
Lemma let_load_step_f (S : static_env) (hp : heap) (rd : read_record)
    (x : variable) (kind : flambda_kind) (bk : block_access_kind)
    (mut : mutability) (field : Z) (y : variable)
    (shs : list (option closure_repr)) (body body' : expr)
    (vars vars' : env) (conts conts' : cont_env) (s1 : state) :
  env_rel_f vars vars' -> CV y = Some shs ->
  match nth (Z.to_nat field) shs None with
  | None => plain_variable M x = true
  | Some r => CH x = Some r
  end ->
  step
    (State (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y]) body)
       vars conts S hp rd)
  = Step s1 ->
  ∃ w w' : value,
    s1 = State body ((x, w) :: vars) conts S hp rd
    ∧ step
        (State
           (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y]) body')
           vars' conts' S hp rd)
      = Step (State body' ((x, w') :: vars') conts' S hp rd)
    ∧ env_rel_f ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Henv Hy Hx Hstep.
  cbn [step exec_named eval_simples eval_simple] in Hstep |- *.
  destruct (lookup y vars) as [v | ] eqn:Hv; [ | discriminate Hstep ].
  destruct (proj2 Henv y shs v Hy Hv) as (v' & -> & Hb).
  cbv beta iota in Hstep |- *.
  destruct Hb as (tag & fs & fs' & -> & -> & Hlen & Hn).
  assert (Hb : brel shs (Value_block tag fs) (Value_block tag fs'))
    by (exists tag, fs, fs'; repeat split; assumption).
  unfold exec_prim in Hstep |- *.
  cbn [forallb argument_bound andb] in Hstep |- *.
  cbn [exec_bound_prim eval_prim eval_unary_primitive] in Hstep |- *.
  destruct (eval_block_load S bk field (Value_block tag fs)) as [w | ] eqn:Hw;
    [ | discriminate Hstep ].
  destruct (brel_load S bk field shs _ _ w Hb Hw) as (w' & Hw' & Hf).
  rewrite Hw'. cbv beta iota in Hstep |- *.
  rewrite <- (frel_kind _ w w' Hf).
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate Hstep ].
  injection Hstep as <-.
  exists w, w'. split; [ reflexivity | split; [ reflexivity | ] ].
  destruct (nth (Z.to_nat field) shs None) as [r | ]; cbn [frel] in Hf.
  - exact (env_rel_f_bind_changed vars vars' x r w w' Henv Hx Hf).
  - subst w'. exact (env_rel_f_bind vars vars' x w Henv Hx).
Qed.

(* The [Let] of a carrier, bound to a carrier of the same shape. *)
Lemma let_alias_step_f (S : static_env) (hp : heap) (rd : read_record)
    (x : variable) (kind : flambda_kind) (y : variable)
    (shs shs' : list (option closure_repr)) (body body' : expr)
    (vars vars' : env) (conts conts' : cont_env) (s1 : state) :
  env_rel_f vars vars' -> CV y = Some shs -> CV x = Some shs' ->
  shapes_eq shs shs' ->
  step (State (Let x kind (Simple (Var y)) body) vars conts S hp rd)
  = Step s1 ->
  ∃ w w' : value,
    s1 = State body ((x, w) :: vars) conts S hp rd
    ∧ step (State (Let x kind (Simple (Var y)) body') vars' conts' S hp rd)
      = Step (State body' ((x, w') :: vars') conts' S hp rd)
    ∧ env_rel_f ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros Henv Hy Hx Heq Hstep.
  cbn [step exec_named eval_named eval_simple] in Hstep |- *.
  destruct (lookup y vars) as [w | ] eqn:Hw; [ | discriminate Hstep ].
  destruct (proj2 Henv y shs w Hy Hw) as (w' & -> & Hb).
  cbv beta iota in Hstep |- *.
  rewrite <- (brel_kind shs w w' Hb).
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate Hstep ].
  injection Hstep as <-.
  exists w, w'. split; [ reflexivity | split; [ reflexivity | ] ].
  exact (env_rel_f_bind_carrier vars vars' x shs' w w' Henv Hx
           (brel_shapes_eq shs shs' w w' Heq Hb)).
Qed.

(* ======================================================================== *)
(* Continuations whose parameters may be carriers                           *)
(* ======================================================================== *)

(* A value given to a parameter of shape [o]: the same in both runs at
   [None], blocks of a carrier of shape [shs] at [Some shs]. *)
Definition pshape (o : option (list (option closure_repr))) (v v' : value)
    : Prop :=
  match o with
  | None => v = v'
  | Some shs => brel shs v v'
  end.

(* Arguments that fit the shapes [os] of the parameters of a
   continuation: plain where the shape is [None], a carrier of the same
   shape where it is [Some shs]. *)
Definition args_fit (os : list (option (list (option closure_repr))))
    (args : list simple) : Prop :=
  ∀ (n : nat) (s : simple),
    nth_error args n = Some s ->
    match nth n os None with
    | None => plain_simple M s = true
    | Some shs =>
      ∃ (y : variable) (shs' : list (option closure_repr)),
        s = Var y ∧ CV y = Some shs' ∧ shapes_eq shs' shs
    end.

(* Parameters of the shapes [os]: plain where the shape is [None], a
   carrier of the same shape where it is [Some shs]. *)
Definition params_fit (os : list (option (list (option closure_repr))))
    (ps : list variable) : Prop :=
  ∀ (n : nat) (p : variable),
    nth_error ps n = Some p ->
    match nth n os None with
    | None => plain_variable M p = true
    | Some shs =>
      ∃ shs' : list (option closure_repr), CV p = Some shs' ∧ shapes_eq shs shs'
    end.

(* Values of the two runs related at the shapes [os]. *)
Definition values_fit (os : list (option (list (option closure_repr))))
    (vs vs' : list value) : Prop :=
  length vs = length vs'
  ∧ ∀ (n : nat) (v v' : value),
      nth_error vs n = Some v -> nth_error vs' n = Some v' ->
      pshape (nth n os None) v v'.

Lemma pshape_vrel (o : option (list (option closure_repr))) (v v' : value) :
  pshape o v v' -> vrel (fun _ => True) v v'.
Proof.
  destruct o as [shs | ]; cbn [pshape]; intros H;
    [ exact (brel_vrel shs v v' H) | subst v'; apply vrel_refl ].
Qed.

Lemma values_fit_tl (os : list (option (list (option closure_repr))))
    (v v' : value) (vs vs' : list value) :
  values_fit os (v :: vs) (v' :: vs') ->
  pshape (nth 0 os None) v v' ∧ values_fit (tl os) vs vs'.
Proof.
  intros [Hlen Hn]. split; [ exact (Hn 0 v v' eq_refl eq_refl) | ].
  split; [ injection Hlen as Hlen; exact Hlen | ].
  intros n a a' Ha Ha'. rewrite <- nth_tl. exact (Hn (S n) a a' Ha Ha').
Qed.

Lemma eval_args_shapes (vars vars' : env) :
  env_rel_f vars vars' ->
  ∀ (args : list simple) (os : list (option (list (option closure_repr))))
    (vs : list value),
    args_fit os args -> eval_simples vars args = Some vs ->
    ∃ vs' : list value,
      eval_simples vars' args = Some vs' ∧ values_fit os vs vs'.
Proof.
  intros Henv. induction args as [ | s args IH]; intros os vs Hargs Hvs.
  - cbn [eval_simples] in Hvs. injection Hvs as <-.
    exists []. split; [ reflexivity | ].
    split; [ reflexivity | intros n a a' Ha; destruct n; discriminate Ha ].
  - cbn [eval_simples] in Hvs |- *.
    destruct (eval_simple vars s) as [v | ] eqn:Hv; [ | discriminate Hvs ].
    destruct (eval_simples vars args) as [vs0 | ] eqn:Hvs0;
      [ | discriminate Hvs ].
    injection Hvs as <-.
    assert (Hargs' : args_fit (tl os) args).
    { intros n s0 Hs0. rewrite <- nth_tl. exact (Hargs (S n) s0 Hs0). }
    destruct (IH (tl os) vs0 Hargs' eq_refl) as (vs0' & Hvs0' & Hlen & Hn).
    rewrite Hvs0'.
    assert (Hs : ∃ v', eval_simple vars' s = Some v'
                       ∧ pshape (nth 0 os None) v v').
    { pose proof (Hargs 0 s eq_refl) as Hok. cbn [nth] in Hok |- *.
      destruct os as [ | o os0]; cbn [pshape] in Hok |- *.
      - exists v. split; [ rewrite (eval_plain_same vars vars' s Henv Hok);
                          exact Hv | reflexivity ].
      - destruct o as [shs | ]; cbn [pshape] in Hok |- *.
        + destruct Hok as (y & shs' & -> & Hy & Heq).
          cbn [eval_simple] in Hv |- *.
          destruct (proj2 Henv y shs' v Hy Hv) as (v' & Hv' & Hb).
          exists v'. split; [ exact Hv' | ].
          exact (brel_shapes_eq shs' shs v v' Heq Hb).
        + exists v. split; [ rewrite (eval_plain_same vars vars' s Henv Hok);
                            exact Hv | reflexivity ]. }
    destruct Hs as (v' & -> & Hvv).
    exists (v' :: vs0'). split; [ reflexivity | ].
    split; [ cbn [length]; rewrite Hlen; reflexivity | ].
    intros [ | n] a a' Ha Ha'; cbn [nth_error] in Ha, Ha'.
    + injection Ha as <-. injection Ha' as <-. exact Hvv.
    + rewrite nth_tl. exact (Hn n a a' Ha Ha').
Qed.

Lemma values_fit_forall2 (os : list (option (list (option closure_repr))))
    (vs vs' : list value) :
  values_fit os vs vs' -> Forall2 (vrel (fun _ => True)) vs vs'.
Proof.
  revert os vs'. induction vs as [ | v vs IH]; intros os [ | v' vs'] Hfit;
    try (destruct Hfit as [Hlen _]; discriminate Hlen); [ constructor | ].
  destruct (values_fit_tl os v v' vs vs' Hfit) as [Hv Hfit'].
  constructor; [ exact (pshape_vrel _ v v' Hv) | exact (IH _ vs' Hfit') ].
Qed.

Lemma forall2_vrel_kinds (vs vs' : list value) :
  Forall2 (vrel (fun _ => True)) vs vs' ->
  map kind_of_value vs' = map kind_of_value vs.
Proof.
  intros H. induction H as [ | v v' vs vs' Hv _ IH]; [ reflexivity | ].
  cbn [map]. rewrite (vrel_kind _ v v' Hv), IH. reflexivity.
Qed.

Lemma shapes_kinds (os : list (option (list (option closure_repr))))
    (vs vs' : list value) :
  values_fit os vs vs' -> map kind_of_value vs' = map kind_of_value vs.
Proof.
  intros H. exact (forall2_vrel_kinds vs vs' (values_fit_forall2 os vs vs' H)).
Qed.

Lemma vrel_const_r (v : value) (c : const) :
  vrel (fun _ => True) v (Value_const c) -> v = Value_const c.
Proof.
  intros H. apply vrel_unfold in H.
  destruct H as [-> | [(r & _ & Hc) | H]]; [ reflexivity | | ].
  - destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & _ & Hv').
    discriminate Hv'.
  - destruct v; cbn in H; contradiction.
Qed.

Lemma values_related_forall2 (R : value -> value -> Prop) :
  ∀ l l' : list value, values_related R l l' -> Forall2 R l l'.
Proof.
  induction l as [ | a l IH]; intros [ | a' l'] H;
    try (exfalso; exact H); constructor; [ apply H | apply IH, H ].
Qed.

(* Values related at shapes are of the subkinds of the first run in the
   second, under static environments that bind the same values. *)
Lemma shapes_subkinds (S S' : static_env)
    (os : list (option (list (option closure_repr)))) (vs vs' : list value)
    (sks : list param_subkind) :
  static_values S' = static_values S -> values_fit os vs vs' ->
  values_of_subkinds S vs sks = true -> values_of_subkinds S' vs' sks = true.
Proof.
  intros Hsv Hfit.
  apply (values_of_subkinds_related_aux (vrel (fun _ => True)) S S').
  - intros c v' H. left. exact (vrel_const _ c v' H).
  - intros v c H. left. exact (vrel_const_r v c H).
  - intros v v' c H Hb. apply vrel_unfold in H.
    destruct H as [<- | [(r & _ & Hc) | H]].
    + unfold boxed_number_of in Hb |- *. rewrite Hsv. exact Hb.
    + destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & -> & _).
      discriminate Hb.
    + destruct v; cbn in H, Hb; try contradiction. discriminate Hb.
  - intros v v' tag fields H Hb. apply vrel_unfold in H.
    destruct H as [<- | [(r & _ & Hc) | H]].
    + exists fields. split; [ unfold block_of in Hb |- *; rewrite Hsv;
                             exact Hb | ].
      clear. induction fields as [ | a fields IH]; constructor;
        [ apply vrel_refl | exact IH ].
    + destruct (crel_exact_closures r _ _ Hc) as (? & ? & ? & ? & -> & _).
      discriminate Hb.
    + destruct v as [ | | | | t fs | | | | ]; cbn in H; try contradiction.
      destruct v' as [ | | | | t' fs' | | | | ]; cbn in H; try contradiction.
      destruct H as [<- Hfs]. cbn [block_of] in Hb. injection Hb as <- <-.
      exists fs'. split; [ reflexivity | ].
      exact (values_related_forall2 _ fs fs' Hfs).
  - intros v v' H. exact (vrel_kind _ v v' H).
  - exact (values_fit_forall2 os vs vs' Hfit).
Qed.

(* Binding parameters of the shapes [os] to values related at them keeps
   the environments related. *)
Lemma bind_params_shapes (ps : list variable) :
  ∀ (os : list (option (list (option closure_repr)))) (vs vs' : list value)
    (vars vars' hv : env),
    params_fit os ps -> values_fit os vs vs' -> env_rel_f vars vars' ->
    bind_params ps vs vars = Some hv ->
    ∃ hv' : env, bind_params ps vs' vars' = Some hv' ∧ env_rel_f hv hv'.
Proof.
  induction ps as [ | p ps IH];
    intros os vs vs' vars vars' hv Hps Hfit Henv Hb.
  - destruct vs as [ | v vs]; [ | discriminate Hb ].
    destruct vs' as [ | v' vs'];
      [ | destruct Hfit as [Hlen _]; discriminate Hlen ].
    cbn [bind_params] in Hb |- *. injection Hb as <-. exists vars'.
    split; [ reflexivity | exact Henv ].
  - destruct vs as [ | v vs]; [ discriminate Hb | ].
    destruct vs' as [ | v' vs'];
      [ destruct Hfit as [Hlen _]; discriminate Hlen | ].
    cbn [bind_params] in Hb |- *.
    destruct (values_fit_tl os v v' vs vs' Hfit) as [Hv Hfit'].
    assert (Hps' : params_fit (tl os) ps).
    { intros n q Hq. rewrite <- nth_tl. exact (Hps (S n) q Hq). }
    apply (IH (tl os) vs vs' ((p, v) :: vars) ((p, v') :: vars') hv Hps'
             Hfit');
      [ | exact Hb ].
    pose proof (Hps 0 p eq_refl) as Hp.
    destruct os as [ | o os0]; cbn [nth pshape] in Hv, Hp.
    + subst v'. exact (env_rel_f_bind vars vars' p v Henv Hp).
    + destruct o as [shs | ]; cbn [pshape] in Hv, Hp.
      * destruct Hp as (shs' & Hp & Heq).
        exact (env_rel_f_bind_carrier vars vars' p shs' v v' Henv Hp
                 (brel_shapes_eq shs shs' v v' Heq Hv)).
      * subst v'. exact (env_rel_f_bind vars vars' p v Henv Hp).
Qed.

(* Where no parameter is a carrier, the values are the same: so are the
   arguments of an exit. *)
Lemma shapes_none_same (os : list (option (list (option closure_repr)))) :
  ∀ vs vs' : list value,
    (∀ n : nat, nth n os None = None) -> values_fit os vs vs' -> vs' = vs.
Proof.
  intros vs. revert os.
  induction vs as [ | v vs IH]; intros os [ | v' vs'] Hnone Hfit;
    try (destruct Hfit as [Hlen _]; discriminate Hlen); [ reflexivity | ].
  destruct (values_fit_tl os v v' vs vs' Hfit) as [Hv Hfit'].
  rewrite (Hnone 0) in Hv. cbn [pshape] in Hv. subst v'.
  f_equal. apply (IH (tl os)); [ | exact Hfit' ].
  intros n. rewrite <- nth_tl. apply Hnone.
Qed.

End Carriers.

(* ======================================================================== *)
(* The relation of the rebuilds with carriers                               *)
(* ======================================================================== *)

(* Shapes of parameters none of which is a carrier. *)
Definition no_carriers (os : list (option (list (option closure_repr))))
    : Prop :=
  ∀ n : nat, nth n os None = None.

Section RelatedV.

Variable M : list (node * unboxed_fields).
Variable CH : variable -> option closure_repr.
Variable CS : code_id -> option code_info.
Variable RCH : bool -> variable -> code_id -> Prop.
Variable W : variable -> Prop.
Variable REM : code_id -> Prop.
Variable CV : variable -> option (list (option closure_repr)).
(* The shapes of the parameters of each continuation. *)
Variable KS : continuation -> list (option (list (option closure_repr))).
(* The continuations some of whose parameters may be carriers: dead in the
   body of code, and at the start of the run, where nothing binds them. *)
Variable DK : list continuation.

Local Abbreviation callee_ok := (callee_ok M CH).
Local Abbreviation args_frame := (args_frame M).
Local Abbreviation set_field_ok := (set_field_ok M CH).
Local Abbreviation new_slots := (new_slots M).
Local Abbreviation call_ok_u := (call_ok_u M CH CS).
Local Abbreviation ind_targets := (ind_targets CS RCH).
Local Abbreviation never_ok := (never_ok M CH CS RCH).
Local Abbreviation code_frame := (code_frame M CH CS).
Local Abbreviation args_fit := (args_fit M CV).
Local Abbreviation params_fit := (params_fit M CV).
Local Abbreviation field_arg_ok := (field_arg_ok M CH).
Local Abbreviation env_rel_f := (env_rel_f M CH CV).
Local Abbreviation env_rel_cw := (env_rel_cw M CH W).

(* Code none of whose continuations is given carriers, and none of whose
   parameters, nor its [my_closure], is a carrier. *)
Definition code_carriers_ok (c : code) : Prop :=
  no_carriers (KS (code_return_continuation c))
  ∧ no_carriers (KS (code_exn_continuation c))
  ∧ (∀ p : variable, p ∈ code_params c -> CV p = None)
  ∧ CV (code_my_closure c) = None.

(* The terms related as [rr] relates them, carriers aside: a continuation
   is given arguments that fit the shapes of its parameters ([KS]), and a
   handler has parameters of them; a call returns to a continuation none
   of whose parameters is a carrier, and so does the body of code, in
   which the continuations of [DK] are dead; and three [Let]s of carriers
   ([rv_block], [rv_load_held], [rv_alias_held]). *)
Inductive rv : list continuation -> expr -> expr -> Prop :=
  | rv_let (D : list continuation)
      (x : variable) (kind : flambda_kind) (d : named)
      (body body' : expr) :
    plain_variable M x = true
    -> FlambdaReaperUnboxingRefinesProofs.named_plain M d = true ->
    (∀ (q : heap_primitive) (args : list simple), d <> Prim (Heap q) args) ->
    rv D body body' -> rv D (Let x kind d body) (Let x kind d body')
  | rv_plain_set (D : list continuation)
      (x : variable) (kind : flambda_kind) (slot : function_slot)
      (decls : list (function_slot * code_id))
      (vs : list (value_slot * simple)) (body body' : expr) :
    plain_variable M x = true ->
    forallb (fun ws => plain_simple M (snd ws)) vs = true ->
    rv D body body' ->
    rv D (Let x kind (Closure_of_set slot decls vs) body)
      (Let x kind (Closure_of_set slot decls vs) body')
  | rv_alloc (D : list continuation)
      (x : variable) (d : named) (fields : unboxed_fields)
      (ls : list (list (variable * flambda_kind * simple)))
      (body body' : expr) :
    fields_of M x = Some fields -> CH x = None -> CV x = None ->
    among x (field_variables M) = false ->
    Forall2 (alloc_entry M x d) fields ls ->
    (∀ (q : heap_primitive) (args : list simple), d <> Prim (Heap q) args) ->
    rv D body body' -> rv D (Let x Value d body) (lets (concat ls) body')
  | rv_alias (D : list continuation)
      (x y : variable) (fields fields_y : unboxed_fields)
      (pairs : list (variable * variable * flambda_kind)) (body body' : expr) :
    fields_of M x = Some fields -> CH x = None -> CV x = None ->
    among x (field_variables M) = false ->
    fields_of M y = Some fields_y -> x <> y ->
    unboxed_field_pairs Value (Unboxed fields) (Unboxed fields_y)
    = Some pairs ->
    rv D body body' ->
    rv D (Let x Value (Simple (Var y)) body) (lets (pairs_lets pairs) body')
  | rv_load (D : list continuation)
      (x : variable) (d : named) (f : field) (s : simple) (y : variable)
      (fields fields_y nested : unboxed_fields)
      (pairs : list (variable * variable * flambda_kind)) (body body' : expr) :
    fields_of M x = Some fields -> CH x = None -> CV x = None ->
    among x (field_variables M) = false ->
    read_of d = Some (f, s) ->
    (s = Var y ∨ ∃ k : flambda_kind, s = Const (Poison k)) ->
    fields_of M y = Some fields_y -> x <> y ->
    (f, Unboxed nested) ∈ fields_y ->
    unboxed_field_pairs Value (Unboxed fields) (Unboxed nested)
    = Some pairs ->
    rv D body body' -> rv D (Let x Value d body) (lets (pairs_lets pairs) body')
  | rv_read (D : list continuation)
      (x : variable) (kind : flambda_kind) (d : named) (f : field)
      (s : simple) (y v : variable) (fields : unboxed_fields)
      (body body' : expr) :
    plain_variable M x = true -> read_of d = Some (f, s) ->
    (s = Var y ∨ ∃ k : flambda_kind, s = Const (Poison k)) ->
    fields_of M y = Some fields -> (f, Not_unboxed v) ∈ fields ->
    rv D body body' ->
    rv D (Let x kind d body) (Let x kind (Simple (Var v)) body')
  | rv_set (D : list continuation)
      (x : variable) (r : closure_repr)
      (decls : list (function_slot * code_id))
      (vs : list (value_slot * simple)) (body body' : expr) :
    CH x = Some r ->
    lookup (current_slot r) (rename_function_decls r decls)
    = lookup (cr_current r) decls ->
    Forall (set_field_ok vs) (cr_fields r) ->
    NoDup (map fst (new_slots r vs)) ->
    rv D body body' ->
    rv D (Let x Value (Closure_of_set (cr_current r) decls vs) body)
      (Let x Value
         (Closure_of_set (current_slot r) (rename_function_decls r decls)
            (new_slots r vs))
         body')
  | rv_proj (D : list continuation)
      (x : variable) (kind : flambda_kind) (d : named) (w : value_slot)
      (s : simple) (y : variable) (r : closure_repr) (sl : value_slot)
      (body body' : expr) :
    plain_variable M x = true -> slot_read d = Some (w, s) ->
    (s = Var y ∨ ∃ k : flambda_kind, s = Const (Poison k)) ->
    CH y = Some r -> (Field_value_slot w, Not_unboxed sl) ∈ cr_fields r ->
    rv D body body' ->
    rv D (Let x kind d body)
      (Let x kind (Project_value_slot_from (current_slot r) sl (Var y))
         body')
  | rv_proj_unboxed (D : list continuation)
      (x : variable) (d : named) (w : value_slot) (s : simple)
      (y : variable) (r : closure_repr) (fields nested : unboxed_fields)
      (pairs : list (variable * variable * flambda_kind)) (body body' : expr) :
    fields_of M x = Some fields -> CH x = None -> CV x = None ->
    among x (field_variables M) = false ->
    slot_read d = Some (w, s) ->
    (s = Var y ∨ ∃ k : flambda_kind, s = Const (Poison k)) ->
    CH y = Some r -> (Field_value_slot w, Unboxed nested) ∈ cr_fields r ->
    unboxed_field_pairs Value (Unboxed fields) (Unboxed nested)
    = Some pairs ->
    rv D body body' ->
    rv D (Let x Value d body) (proj_lets (current_slot r) (Var y) pairs body')
  | rv_static (D : list continuation) (bs bs' : list static_binding)
      (body body' : expr) :
    rv_bindings bs bs' -> rv D body body' ->
    rv D (Let_static bs body) (Let_static bs' body')
  | rv_let_cont (D : list continuation) (k : continuation)
      (ps : list variable) (md : handler_metadata) (h h' body body' : expr) :
    params_fit (KS k) ps -> rv D h h' ->
    rv (without [k] D) body body' ->
    rv D (Let_cont_non_recursive k (Handler ps md h) body)
      (Let_cont_non_recursive k (Handler ps md h') body')
  | rv_let_cont_rec (D : list continuation)
      (hs hs' : list (continuation * continuation_handler))
      (body body' : expr) :
    rv_handlers (without (map fst hs) D) hs hs' ->
    rv (without (map fst hs) D) body body' ->
    rv D (Let_cont_recursive hs body) (Let_cont_recursive hs' body')
  | rv_apply_cont (D : list continuation) (ac : apply_cont) :
    args_fit (KS (ac_continuation ac)) (ac_args ac) ->
    ac_continuation ac ∉ D ->
    rv D (Apply_cont ac) (Apply_cont ac)
  | rv_switch (D : list continuation) (scrutinee : simple)
      (arms : list (Z * apply_cont)) :
    plain_simple M scrutinee = true ->
    (∀ arm : Z * apply_cont,
       arm ∈ arms ->
       args_fit (KS (ac_continuation (snd arm))) (ac_args (snd arm))) ->
    (∀ arm : Z * apply_cont, arm ∈ arms -> ac_continuation (snd arm) ∉ D) ->
    rv D (Switch scrutinee arms) (Switch scrutinee arms)
  | rv_invalid (D : list continuation) : rv D Invalid Invalid
  | rv_call (D : list continuation) (ap : apply_expr) (id : code_id)
      (ci : code_info) (args' : list simple) (aa' : arity) :
    ap_call_kind ap = Direct id -> CS id = Some ci ->
    callee_ok ci (ap_callee ap) ->
    args_frame ci ap args' aa' ->
    forallb (plain_simple M) (exn_extra_simples ap) = true ->
    length (ap_args_arity ap) = ci_nparams ci ->
    ap_continuation ap ∉ D -> ap_exn_continuation ap ∉ D ->
    no_carriers (KS (ap_continuation ap)) ->
    no_carriers (KS (ap_exn_continuation ap)) ->
    rv D (Apply ap) (Apply (with_args ap args' aa'))
  (* A call of a plain variable whose code is not known. *)
  | rv_call_ind (D : list continuation) (ap : apply_expr) (f : variable) :
    ap_callee ap = Var f -> plain_variable M f = true -> ind_targets ap f ->
    forallb (plain_simple M) (ap_args ap) = true ->
    forallb (plain_simple M) (exn_extra_simples ap) = true ->
    ap_continuation ap ∉ D -> ap_exn_continuation ap ∉ D ->
    no_carriers (KS (ap_continuation ap)) ->
    no_carriers (KS (ap_exn_continuation ap)) ->
    rv D (Apply ap) (Apply ap)
  (* A call of code that never returns, each run returning anywhere: the
     second run's continuation is dead. *)
  | rv_call_never (D : list continuation) (ap : apply_expr) (k : continuation) :
    never_ok ap -> k ∈ D -> ap_exn_continuation ap ∉ D ->
    no_carriers (KS (ap_exn_continuation ap)) ->
    rv D (Apply ap) (Apply (with_continuation ap k))
  (* The same, returning in the second run to a handler [Invalid]. *)
  | rv_call_never_r (D : list continuation) (ap : apply_expr)
      (w : continuation) (wps : list variable) (wmd : handler_metadata) :
    never_ok ap ->
    w <> ap_exn_continuation ap -> ap_exn_continuation ap ∉ D ->
    no_carriers (KS (ap_exn_continuation ap)) ->
    rv D (Apply ap)
      (Let_cont_non_recursive w (Handler wps wmd Invalid)
         (Apply (with_continuation ap w)))
  (* The same, returning in the first run to a wrapper. *)
  | rv_call_never_wraps (D : list continuation) (ap : apply_expr)
      (wc : continuation) (cps : list variable) (cmd : handler_metadata)
      (hb : expr) (w : continuation) (wps : list variable)
      (wmd : handler_metadata) :
    never_ok ap ->
    wc <> ap_exn_continuation ap -> w <> ap_exn_continuation ap ->
    ap_exn_continuation ap ∉ D ->
    no_carriers (KS (ap_exn_continuation ap)) ->
    rv D (Let_cont_non_recursive wc (Handler cps cmd hb) (Apply ap))
      (Let_cont_non_recursive w (Handler wps wmd Invalid)
         (Apply (with_continuation ap w)))
  (* A handler that only the first run binds, which is dead. *)
  | rv_let_cont_never (D : list continuation) (k : continuation)
      (h : continuation_handler) (body body' : expr) :
    k ∉ free_continuations_of_expr body' -> rv (k :: D) body body' ->
    rv D (Let_cont_non_recursive k h body) body'
  (* A call of [rv_call] that returns through a wrapper in each run, of
     parameters of [W]: the wrappers give its continuation [k] what the
     callee returns alike. *)
  | rv_call_wraps (D : list continuation) (ap : apply_expr) (id : code_id)
      (ci : code_info) (args' : list simple) (aa' : arity)
      (k wc : continuation) (cps : list variable)
      (cmd : handler_metadata) (cargs : list simple) (w : continuation)
      (wps : list variable) (wmd : handler_metadata) (wargs : list simple) :
    call_ok_u ap id ci args' aa' ->
    wc <> ap_exn_continuation ap -> w <> ap_exn_continuation ap ->
    k ∉ D -> ap_exn_continuation ap ∉ D ->
    no_carriers (KS k) -> no_carriers (KS (ap_exn_continuation ap)) ->
    (∀ z : variable, z ∈ cps ++ wps -> W z) ->
    wrap_ok cps cmd cargs wps wmd wargs ->
    rv D
      (Let_cont_non_recursive wc (Handler cps cmd (wrapper_body k cargs))
         (Apply (with_continuation ap wc)))
      (Let_cont_non_recursive w (Handler wps wmd (wrapper_body k wargs))
         (Apply (with_continuation (with_args ap args' aa') w)))
  (* A call of unknown arity of a plain variable [f] whose code is not
     known, which may over-apply: the code that the flow may bring to the
     closure of what [f] holds, and the code that what is left of an
     over-application may call, have their [my_closure] plain. *)
  | rv_call_over (D : list continuation) (ap : apply_expr) (f : variable) :
    ap_callee ap = Var f -> plain_variable M f = true ->
    ap_call_kind ap = Indirect_unknown_arity ->
    (∀ (id : code_id) (ci : code_info),
       RCH false f id ∨ REM id -> CS id = Some ci -> ci_plain ci)
    -> forallb (plain_simple M) (ap_args ap) = true ->
    forallb (plain_simple M) (exn_extra_simples ap) = true ->
    ap_continuation ap ∉ D -> ap_exn_continuation ap ∉ D ->
    no_carriers (KS (ap_continuation ap)) ->
    no_carriers (KS (ap_exn_continuation ap)) ->
    rv D (Apply ap) (Apply ap)
  (* The [Let] of a block made of plain and changed names, bound to a
     carrier of the shapes of its arguments. *)
  | rv_block (D : list continuation) (x : variable) (kind : flambda_kind)
      (tag : Z) (args : list simple) (shs : list (option closure_repr))
      (body body' : expr) :
    CV x = Some shs ->
    (∀ (n : nat) (s : simple),
       nth_error args n = Some s -> field_arg_ok (nth n shs None) s) ->
    rv D body body' ->
    rv D
      (Let x kind (Prim (Variadic (Make_block (Block_kind_values tag))) args)
         body)
      (Let x kind (Prim (Variadic (Make_block (Block_kind_values tag))) args)
         body')
  (* The [Let] of a load from a carrier: a plain name, or a changed name of
     the representation of the closures that the field holds. *)
  | rv_load_held (D : list continuation) (x : variable) (kind : flambda_kind)
      (bk : block_access_kind) (mut : mutability) (field : Z) (y : variable)
      (shs : list (option closure_repr)) (body body' : expr) :
    CV y = Some shs ->
    match nth (Z.to_nat field) shs None with
    | None => plain_variable M x = true
    | Some r => CH x = Some r
    end ->
    rv D body body' ->
    rv D (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y]) body)
      (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y]) body')
  (* The [Let] of a carrier, bound to a carrier of the same shape. *)
  | rv_alias_held (D : list continuation) (x : variable) (kind : flambda_kind)
      (y : variable) (shs shs' : list (option closure_repr))
      (body body' : expr) :
    CV y = Some shs -> CV x = Some shs' -> shapes_eq shs shs' ->
    rv D body body' ->
    rv D (Let x kind (Simple (Var y)) body) (Let x kind (Simple (Var y)) body')
with rv_handlers : list continuation
    -> list (continuation * continuation_handler)
    -> list (continuation * continuation_handler) -> Prop :=
  | rv_handlers_nil (D : list continuation) : rv_handlers D [] []
  | rv_handlers_cons (D : list continuation) (k : continuation)
      (ps : list variable) (md : handler_metadata) (h h' : expr)
      (hs hs' : list (continuation * continuation_handler)) :
    params_fit (KS k) ps -> rv D h h' ->
    rv_handlers D hs hs' ->
    rv_handlers D ((k, Handler ps md h) :: hs) ((k, Handler ps md h') :: hs')
with rv_bindings : list static_binding -> list static_binding -> Prop :=
  | rv_bindings_nil : rv_bindings [] []
  | rv_bindings_symbol (b : static_binding) (bs bs' : list static_binding) :
    FlambdaReaperUnboxingRefinesProofs.local_binding M b = true ->
    rv_bindings bs bs' -> rv_bindings (b :: bs) (b :: bs')
  | rv_bindings_deleted (id : code_id) (bs bs' : list static_binding) :
    rv_bindings bs bs' ->
    rv_bindings (Bind_deleted_code id :: bs) (Bind_deleted_code id :: bs')
  | rv_bindings_code (id : code_id) (c c' : code) (ci : code_info)
      (bs bs' : list static_binding) :
    code_frame id c c' ci ->
    code_carriers_ok c ->
    rv (code_dead ci c ++ DK) (code_body c) (code_body c') ->
    (∀ k : continuation,
       k ∈ free_continuations_of_expr (code_body c') -> k ∉ DK) ->
    rv_bindings bs bs' ->
    rv_bindings (Bind_code id c :: bs) (Bind_code id c' :: bs').


Definition code_rel_v (id : code_id) (c c' : code) : Prop :=
  ∃ ci : code_info,
    code_frame id c c' ci ∧ code_carriers_ok c
    ∧ rv (code_dead ci c ++ DK) (code_body c) (code_body c').

Definition statics_rel_v (S S' : static_env) : Prop :=
  static_values S' = static_values S
  ∧ map fst (static_code S') = map fst (static_code S)
  ∧ ∀ (id : code_id) (c : code),
      lookup id (static_code S) = Some c ->
      ∃ c' : code, lookup id (static_code S') = Some c' ∧ code_rel_v id c c'.

(* Frames related, given values of the shapes [os]: a handler has
   parameters of the shapes, and holds frames related at the shapes of
   the continuations not in its [D]; the other frames are given values
   none of which is a carrier. *)
Inductive cont_rel_v : list (option (list (option closure_repr))) ->
    cont_value -> cont_value -> Prop :=
  | cont_rel_v_closure (os : list (option (list (option closure_repr))))
      (D : list continuation) (ps : list variable)
      (md : handler_metadata) (h h' : expr) (vars vars' : env)
      (conts conts' : cont_env)
      (rec rec' : list (continuation * continuation_handler)) :
    params_fit os ps ->
    rv (without (map fst rec) D) h h' -> env_rel_f vars vars' ->
    (∀ k : continuation,
       k ∉ D -> cont_rel_v (KS k) (resolve k conts) (resolve k conts')) ->
    rv_handlers (without (map fst rec) D) rec rec' ->
    cont_rel_v os (Closure (Handler ps md h) vars conts rec)
      (Closure (Handler ps md h') vars' conts' rec')
  | cont_rel_v_outer (os : list (option (list (option closure_repr))))
      (k : continuation) :
    no_carriers os -> cont_rel_v os (Outer k) (Outer k)
  | cont_rel_v_extra (os : list (option (list (option closure_repr))))
      (c c' : cont_value) (extra : list value) :
    no_carriers os -> cont_rel_v [] c c' ->
    cont_rel_v os (Extra_args c extra) (Extra_args c' extra)
  (* The wrappers of a call, made at related states. *)
  | cont_rel_v_wrap (os : list (option (list (option closure_repr))))
      (cps : list variable) (cmd : handler_metadata)
      (k : continuation) (cargs : list simple) (cvars : env)
      (cconts : cont_env) (wps : list variable) (wmd : handler_metadata)
      (wargs : list simple) (wvars : env) (wconts : cont_env) :
    no_carriers os ->
    cont_rel_v [] (resolve k cconts) (resolve k wconts) ->
    env_rel_f cvars wvars ->
    (∀ z : variable, z ∈ cps ++ wps -> W z) ->
    wrap_ok cps cmd cargs wps wmd wargs ->
    cont_rel_v os
      (Closure (Handler cps cmd (wrapper_body k cargs)) cvars cconts [])
      (Closure (Handler wps wmd (wrapper_body k wargs)) wvars wconts [])
  (* What is left of an over-application in both runs, the code of [REM]
     having its [my_closure] plain. *)
  | cont_rel_v_over (os : list (option (list (option closure_repr))))
      (remaining : list value) (ra rta : arity)
      (c c' e e' : cont_value) :
    no_carriers os -> cont_rel_v [] c c' -> cont_rel_v [] e e' ->
    (∀ (id : code_id) (ci : code_info),
       REM id -> CS id = Some ci -> ci_plain ci) ->
    cont_rel_v os (Over_application remaining ra rta c e)
      (Over_application remaining ra rta c' e').

Definition conts_rel_v (D : list continuation) (conts conts' : cont_env)
    : Prop :=
  ∀ k : continuation,
    k ∉ D -> cont_rel_v (KS k) (resolve k conts) (resolve k conts').

Definition related_main_v (s t : state) : Prop :=
  ∃ D : list continuation,
  rv D (state_expr s) (state_expr t)
  ∧ env_rel_f (state_vars s) (state_vars t)
  ∧ conts_rel_v D (state_conts s) (state_conts t)
  ∧ statics_rel_v (state_statics s) (state_statics t)
  ∧ state_heap s = empty_heap ∧ state_heap t = empty_heap
  ∧ state_reads s = state_reads t.

Definition related_call_v (s t : state) : Prop :=
  ∃ (ap : apply_expr) (k2 : continuation) (id : code_id) (ci : code_info)
    (args' : list simple) (aa' : arity),
    state_expr s = Apply ap
    ∧ state_expr t = Apply (with_continuation (with_args ap args' aa') k2)
    ∧ call_ok_u ap id ci args' aa'
    ∧ env_rel_f (state_vars s) (state_vars t)
    ∧ cont_rel_v [] (resolve (ap_continuation ap) (state_conts s))
        (resolve k2 (state_conts t))
    ∧ cont_rel_v [] (resolve (ap_exn_continuation ap) (state_conts s))
        (resolve (ap_exn_continuation ap) (state_conts t))
    ∧ statics_rel_v (state_statics s) (state_statics t)
    ∧ state_heap s = empty_heap ∧ state_heap t = empty_heap
    ∧ state_reads s = state_reads t.

Definition related_pending_v (s t : state) : Prop :=
  ∃ ac ac' : apply_cont,
    state_expr s = Apply_cont ac ∧ state_expr t = Apply_cont ac'
    ∧ ac_continuation ac' = ac_continuation ac
    ∧ cont_rel_v [] (resolve (ac_continuation ac) (state_conts s))
        (resolve (ac_continuation ac) (state_conts t))
    ∧ (∀ vs : list value,
         eval_simples (state_vars s) (ac_args ac) = Some vs ->
         eval_simples (state_vars t) (ac_args ac') = Some vs)
    ∧ env_rel_cw (state_vars s) (state_vars t)
    ∧ statics_rel_v (state_statics s) (state_statics t)
    ∧ state_heap s = empty_heap ∧ state_heap t = empty_heap
    ∧ state_reads s = state_reads t.

Definition related_v (s t : state) : Prop :=
  related_main_v s t ∨ related_call_v s t ∨ related_pending_v s t.

End RelatedV.

Scheme rv_mut := Induction for rv Sort Prop
  with rv_handlers_mut := Induction for rv_handlers Sort Prop
  with rv_bindings_mut := Induction for rv_bindings Sort Prop.
Combined Scheme rv_comb from rv_mut, rv_handlers_mut, rv_bindings_mut.
Section SimulationV.

Variable M : list (node * unboxed_fields).
Hypothesis M_distinct : distinct (field_variables M) = true.
Variable CH : variable -> option closure_repr.
Hypothesis CH_M : ∀ (x : variable) (r : closure_repr),
  CH x = Some r -> fields_of M x = Some [].
Hypothesis CH_fresh : ∀ (x : variable) (r : closure_repr),
  CH x = Some r -> among x (field_variables M) = false.
Variable CS : code_id -> option code_info.
Variable RCH : bool -> variable -> code_id -> Prop.
Variable W : variable -> Prop.
Variable REM : code_id -> Prop.
Variable CV : variable -> option (list (option closure_repr)).
Hypothesis CV_M : ∀ (x : variable) (shs : list (option closure_repr)),
  CV x = Some shs -> fields_of M x = Some [].
Hypothesis CV_fresh : ∀ (x : variable) (shs : list (option closure_repr)),
  CV x = Some shs -> among x (field_variables M) = false.
Hypothesis CV_CH : ∀ (x : variable) (shs : list (option closure_repr)),
  CV x = Some shs -> CH x = None.
Variable KS : continuation -> list (option (list (option closure_repr))).
Variable DK : list continuation.
Hypothesis DK_KS : ∀ k : continuation, k ∉ DK -> no_carriers (KS k).

Local Abbreviation bind_params_shapes :=
  (bind_params_shapes M CH CH_M CV CV_M CV_fresh CV_CH).
Local Abbreviation eval_args_shapes := (eval_args_shapes M CH CV).
Local Abbreviation env_rel_f_bind := (env_rel_f_bind M CH CH_M CV CV_M).
Local Abbreviation env_rel_f_empty := (env_rel_f_empty M CH CV).
Local Abbreviation let_block_step_f :=
  (let_block_step_f M CH CV CV_M CV_fresh CV_CH).
Local Abbreviation let_load_step_f :=
  (let_load_step_f M CH CH_M CH_fresh CV CV_M CV_CH).
Local Abbreviation let_alias_step_f :=
  (let_alias_step_f M CH CV CV_M CV_fresh CV_CH).
Local Abbreviation env_rel_f_bind_changed :=
  (env_rel_f_bind_changed M CH CH_M CH_fresh CV CV_CH).
Local Abbreviation env_rel_f_bind_fields :=
  (env_rel_f_bind_fields M CH CH_fresh CV CV_fresh).
Local Abbreviation env_rel_f_bind_carrier :=
  (env_rel_f_bind_carrier M CH CV CV_M CV_fresh CV_CH).

Lemma plain_not_changed (x : variable) :
  plain_variable M x = true -> CH x = None.
Proof.
  intros Hx. destruct (CH x) as [r | ] eqn:E; [ | reflexivity ].
  exfalso. exact (plain_not_unboxed M x [] Hx (CH_M x r E)).
Qed.

Lemma fields_hold_nil (vars' : env) (w : value) : fields_hold vars' [] w.
Proof.
  intros p v k Hp. apply upath_unboxed_inv in Hp as (f & u & p0 & _ & [] & _).
Qed.

(* A variable not among the variables of the fields of an unboxed name
   leaves what they hold as it is. *)
Lemma fields_hold_other (vars' : env) (x : variable) (w' : value)
    (fields : unboxed_fields) (w : value) :
  (∀ (p : list field) (v : variable) (k : flambda_kind),
     upath Value (Unboxed fields) p v k -> v <> x) ->
  fields_hold vars' fields w -> fields_hold ((x, w') :: vars') fields w.
Proof.
  intros Hne Hhold p v k Hp. destruct (Hhold p v k Hp) as (w0 & H1 & H2 & H3).
  exists w0. split; [ exact H1 | split; [ | exact H3 ] ].
  rewrite lookup_other by exact (Hne p v k Hp). exact H2.
Qed.

Lemma env_rel_c_bind (vars vars' : env) (x : variable) (w : value) :
  env_rel_c M CH vars vars' -> plain_variable M x = true ->
  env_rel_c M CH ((x, w) :: vars) ((x, w) :: vars').
Proof.
  intros [Hrel Hch] Hx. split; [ exact (env_rel_bind M _ _ x w Hrel
                                          Hx) | ].
  intros y r w0 Hy Hl.
  assert (Hne : y <> x)
    by (intros ->; rewrite (plain_not_changed x Hx) in Hy; discriminate Hy).
  rewrite lookup_other in Hl |- * by exact Hne. exact (Hch y r w0 Hy Hl).
Qed.

Lemma env_rel_c_bind_changed (vars vars' : env) (x : variable)
    (r : closure_repr) (w w' : value) :
  env_rel_c M CH vars vars' -> CH x = Some r -> crel_exact r w w' ->
  env_rel_c M CH ((x, w) :: vars) ((x, w') :: vars').
Proof.
  intros [[Hplain Hfs] Hch] Hx Hc. split; [ split | ].
  - intros z Hz.
    assert (Hne : z <> x)
      by (intros ->; rewrite (plain_not_changed x Hz) in Hx; discriminate Hx).
    rewrite !lookup_other by exact Hne. exact (Hplain z Hz).
  - intros y fy w0 Hy Hl. destruct (Pos.eq_dec y x) as [-> | Hne].
    + rewrite (CH_M x r Hx) in Hy. injection Hy as <-. apply fields_hold_nil.
    + rewrite lookup_other in Hl by exact Hne.
      apply fields_hold_other; [ | exact (Hfs y fy w0 Hy Hl) ].
      intros p v k Hp ->.
      pose proof (field_variables_in M y fy x Hy
                    (upath_leaf_in fy p x k Hp)) as Hin.
      apply among_In in Hin. rewrite (CH_fresh x r Hx) in Hin.
      discriminate Hin.
  - intros y r' w0 Hy Hl. destruct (Pos.eq_dec y x) as [-> | Hne].
    + rewrite lookup_head in Hl |- *. injection Hl as <-.
      rewrite Hx in Hy. injection Hy as <-. exists w'.
      split; [ reflexivity | exact Hc ].
    + rewrite lookup_other in Hl |- * by exact Hne. exact (Hch y r' w0 Hy Hl).
Qed.

(* The run of the second binds the variables of the fields of [x], and
   nothing else; the first binds [x], an unboxed name. *)
Lemma env_rel_c_bind_fields (vars vars' vars1 : env) (x : variable)
    (fields : unboxed_fields) (w : value) :
  env_rel_c M CH vars vars' -> fields_of M x = Some fields -> CH x = None ->
  (∀ z : variable,
     z ∉ leaf_variables fields -> lookup z vars1 = lookup z vars') ->
  fields_hold vars1 fields w ->
  env_rel_c M CH ((x, w) :: vars) vars1.
Proof.
  intros [Hrel Hch] Hx Hxc Hother Hhold. split.
  - exact (env_rel_bind_fields M M_distinct vars vars' vars1 x fields w Hrel
             Hx Hother Hhold).
  - intros y r w0 Hy Hl.
    assert (Hne : y <> x) by (intros ->; rewrite Hxc in Hy; discriminate Hy).
    rewrite lookup_other in Hl by exact Hne.
    rewrite Hother; [ exact (Hch y r w0 Hy Hl) | ].
    intros Hin. pose proof (field_variables_in M x fields y Hx Hin) as Hfv.
    apply among_In in Hfv. rewrite (CH_fresh y r Hy) in Hfv.
    discriminate Hfv.
Qed.

Lemma env_rel_c_empty : env_rel_c M CH [] [].
Proof.
  split; [ exact (env_rel_empty M) | ]. intros x r w _ Hl. discriminate Hl.
Qed.



(* The new slots of a set related are bound in the second run to what
   the old slots hold in the first, at the paths of their fields. *)
Lemma new_slots_eval (vars vars' : env) (r : closure_repr)
    (vs : list (value_slot * simple)) (vs1 : list (value_slot * value)) :
  env_rel M vars vars' -> Forall (set_field_ok M CH vs) (cr_fields r) ->
  NoDup (map fst (new_slots M r vs)) ->
  eval_value_slots vars vs = Some vs1 ->
  ∃ vs2 : list (value_slot * value),
    eval_value_slots vars' (new_slots M r vs) = Some vs2
    ∧ ∀ (w : value_slot) (u : unboxed_field),
        (Field_value_slot w, u) ∈ cr_fields r ->
        ∃ v0 : value, lookup w vs1 = Some v0 ∧ slot_holds vs2 u v0.
Proof.
  intros Hrel Hok Hnd Hvs1. rewrite Forall_forall in Hok.
  (* What each field makes. *)
  assert (Hfield : ∀ (w : value_slot) (u : unboxed_field),
            (Field_value_slot w, u) ∈ cr_fields r ->
            ∃ (a : simple) (v0 : value),
              lookup w vs = Some a ∧ eval_simple vars a = Some v0
              ∧ lookup w vs1 = Some v0
              ∧ match u with
                | Not_unboxed s =>
                  new_slot M vs (Field_value_slot w, u) = [(s, a)]
                  ∧ eval_simple vars' a = Some v0
                | Unboxed nested =>
                  ∃ (b : variable) (fb : unboxed_fields)
                    (pairs : list (variable * variable * flambda_kind)),
                    new_slot M vs (Field_value_slot w, u)
                    = map (fun '(s, x, _) => (s, Var x)) pairs
                    ∧ unboxed_field_pairs Value (Unboxed nested) (Unboxed fb)
                      = Some pairs
                    ∧ fields_hold vars' fb v0
                end).
  { intros w u Hin. specialize (Hok _ Hin). cbn [set_field_ok] in Hok.
    destruct Hok as (a & Ha & Hu).
    destruct (eval_value_slots_lookup vars vs vs1 w a Hvs1 Ha)
      as (v0 & Hv0 & Hl0).
    exists a, v0. split; [ exact Ha | split; [ exact Hv0 | ] ].
    split; [ exact Hl0 | ]. unfold new_slot. rewrite Ha.
    destruct u as [s | nested].
    - split; [ reflexivity | ].
      rewrite <- (plain_simple_eval M vars vars' a Hrel Hu). exact Hv0.
    - destruct Hu as (b & fb & pairs & -> & _ & Hb & Hp).
      exists b, fb, pairs. rewrite Hb, Hp.
      split; [ reflexivity | split; [ reflexivity | ] ].
      exact (proj2 Hrel b fb v0 Hb Hv0). }
  destruct (eval_value_slots_some vars' (new_slots M r vs)) as (vs2 & Hvs2).
  { intros s a' Hin. unfold new_slots in Hin.
    apply in_flat_map in Hin as ([f u] & Hfu & Hin).
    destruct f as [ | w | | | | | | | ];
      try (cbn [new_slot] in Hin; destruct Hin; fail).
    destruct (Hfield w u Hfu) as (a & v0 & _ & _ & _ & Hcase).
    destruct u as [s0 | nested].
    - destruct Hcase as [Heq Hv']. rewrite Heq in Hin.
      destruct Hin as [Heq' | []]. injection Heq' as <- <-.
      exists v0. exact Hv'.
    - destruct Hcase as (b & fb & pairs & Heq & Hp & Hhold).
      rewrite Heq in Hin. apply in_map_iff in Hin as ([[s1 x] k] & Heq' & Hin).
      injection Heq' as <- <-.
      destruct (pairs_hold vars' nested fb v0 pairs Hp Hhold)
        as (_ & Hseconds & _).
      destruct (Hseconds s1 x k Hin) as (_ & w' & Hl' & _).
      exists w'. exact Hl'. }
  exists vs2. split; [ exact Hvs2 | ].
  intros w u Hin.
  destruct (Hfield w u Hin) as (a & v0 & _ & _ & Hl0 & Hcase).
  exists v0. split; [ exact Hl0 | ].
  assert (Hsub : ∀ e, e ∈ new_slot M vs (Field_value_slot w, u) ->
                   e ∈ new_slots M r vs)
    by (intros e He; unfold new_slots; apply in_flat_map;
        exists (Field_value_slot w, u); split; assumption).
  destruct u as [s | nested]; cbn [slot_holds].
  - destruct Hcase as [Heq Hv'].
    apply (eval_value_slots_in vars' _ vs2 s a v0 Hvs2 Hnd); [ | exact Hv' ].
    apply Hsub. rewrite Heq. left. reflexivity.
  - destruct Hcase as (b & fb & pairs & Heq & Hp & Hhold).
    destruct (pairs_hold vars' nested fb v0 pairs Hp Hhold)
      as (_ & Hseconds & Hpaths).
    intros p s k Hpath.
    destruct (Hpaths p s k Hpath) as (x & w' & Hin' & Hl' & Hpw).
    destruct (Hseconds s x k Hin') as (_ & w'' & Hl'' & Hk).
    rewrite Hl' in Hl''. injection Hl'' as <-.
    exists w'. split; [ exact Hpw | split; [ | exact Hk ] ].
    apply (eval_value_slots_in vars' _ vs2 s (Var x) w' Hvs2 Hnd);
      [ | exact Hl' ].
    apply Hsub. rewrite Heq. apply in_map_iff. exists (s, x, k).
    split; [ reflexivity | exact Hin' ].
Qed.


(* The keys of the value slots of a closure made: those of its slots. *)
Lemma eval_value_slots_keys (vars : env) (l : list (value_slot * simple))
    (vs : list (value_slot * value)) :
  eval_value_slots vars l = Some vs -> map fst vs = map fst l.
Proof.
  revert vs. induction l as [ | [w0 s0] l IH]; intros vs Hl;
    [ injection Hl as <-; reflexivity | ].
  cbn [eval_value_slots] in Hl.
  destruct (eval_simple vars s0) as [v0 | ]; [ | discriminate Hl ].
  destruct (eval_value_slots vars l) as [vs0 | ] eqn:Hvs0;
    [ | discriminate Hl ].
  cbn in Hl. injection Hl as <-. cbn [map fst]. f_equal. exact (IH vs0 eq_refl).
Qed.

(* The new slots of the fields of a set related are the leaves of the
   fields, in their order. *)
Lemma new_slots_keys_c (vs : list (value_slot * simple))
    (fields : unboxed_fields) :
  Forall (set_field_ok M CH vs) fields ->
  map fst (flat_map (new_slot M vs) fields) = map fst (fields_leaves fields).
Proof.
  induction 1 as [ | [f u] fields Hfu _ IH]; [ reflexivity | ].
  cbn [flat_map]. rewrite leaves_cons, !map_app, IH. f_equal.
  destruct f; try contradiction. cbn [set_field_ok] in Hfu.
  destruct Hfu as (a & Ha & Hu). unfold new_slot. rewrite Ha.
  destruct u as [s | nested]; [ reflexivity | ].
  destruct Hu as (b & fb & pairs & -> & _ & Hb & Hp). rewrite Hb, Hp.
  rewrite map_map. cbn [field_kind].
  destruct (pairs_spec _ _ _ _ Hp) as (_ & _ & Hc & _).
  rewrite <- Hc. apply map_ext. intros [[s x] k]. reflexivity.
Qed.

(* The closures of a set whose representation changes, made by the two
   runs from related environments, are related by [crel_exact]. *)
Lemma set_crel_exact (vars : env) (r : closure_repr)
    (decls : list (function_slot * code_id))
    (vs : list (value_slot * simple)) (vs1 vs2 : list (value_slot * value))
    (code : code_id) :
  lookup (cr_current r) decls = Some code ->
  lookup (current_slot r) (rename_function_decls r decls)
  = lookup (cr_current r) decls ->
  Forall (set_field_ok M CH vs) (cr_fields r) ->
  NoDup (map fst (new_slots M r vs)) ->
  eval_value_slots vars (new_slots M r vs) = Some vs2 ->
  (∀ (w : value_slot) (u : unboxed_field),
     (Field_value_slot w, u) ∈ cr_fields r ->
     ∃ v0 : value, lookup w vs1 = Some v0 ∧ slot_holds vs2 u v0) ->
  crel_exact r (Value_closure_of_set (cr_current r) decls vs1)
    (Value_closure_of_set (current_slot r) (rename_function_decls r decls)
       vs2).
Proof.
  intros Hcode Hdecls Hok Hnd Hvs2 Hslots.
  assert (Hkeys : map fst vs2 = map fst (fields_leaves (cr_fields r))).
  { rewrite (eval_value_slots_keys _ _ _ Hvs2). unfold new_slots.
    exact (new_slots_keys_c vs (cr_fields r) Hok). }
  split.
  - exists decls, vs1, vs2.
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact Hdecls | exact Hslots ].
  - exists decls, vs1, vs2.
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ rewrite Hcode; discriminate | split; [ exact Hkeys | ] ].
    split; [ rewrite (eval_value_slots_keys _ _ _ Hvs2); exact Hnd | ].
    intros [f u] Hin. rewrite Forall_forall in Hok.
    pose proof (Hok _ Hin) as Hf. destruct f; try contradiction.
    eexists _, _. reflexivity.
Qed.

(* The [Let]s that the unboxing makes of the fields of [x], of simples,
   run, and bind them as the relation asks. *)
Lemma lets_case_c (vars vars' : env) (x : variable) (fields : unboxed_fields)
    (w : value) (l : list (variable * flambda_kind * simple)) (body : expr)
    (conts : cont_env) (S : static_env) (hp : heap) (rcd : read_record) :
  env_rel_f M CH CV vars vars' -> fields_of M x = Some fields ->
  CH x = None -> CV x = None ->
  map lets_variable l = leaf_variables fields ->
  (∀ (v : variable) (kind : flambda_kind) (s : simple) (v' : variable),
     (v, kind, s) ∈ l -> v' ∈ leaf_variables fields -> s <> Var v') ->
  (∀ (v : variable) (kind : flambda_kind) (s : simple),
     (v, kind, s) ∈ l ->
     ∃ w' : value, eval_simple vars' s = Some w' ∧ kind_of_value w' = kind) ->
  (∀ (p : list field) (v : variable) (k : flambda_kind),
     upath Value (Unboxed fields) p v k ->
     ∃ (s : simple) (w' : value),
       (v, k, s) ∈ l ∧ eval_simple vars' s = Some w'
       ∧ path_value p w = Some w') ->
  ∃ vars1 : env,
    run (length l) (State (lets l body) vars' conts S hp rcd)
    = Step (State body vars1 conts S hp rcd)
    ∧ env_rel_f M CH CV ((x, w) :: vars) vars1.
Proof.
  intros Hvars Hx Hxc Hxv Hvl Hread Heval Hpaths.
  destruct (lets_run l body vars' conts S hp rcd)
    as (vars1 & Hrun & Hother & Hbound).
  - rewrite Hvl. exact (leaves_nodup M M_distinct x fields Hx).
  - intros v kind s v' Hin Hv'. rewrite Hvl in Hv'.
    exact (Hread v kind s v' Hin Hv').
  - exact Heval.
  - exists vars1. split; [ exact Hrun | ].
    apply (env_rel_f_bind_fields vars vars' vars1 x fields w M_distinct Hvars
             Hx Hxc Hxv).
    + intros z Hz. apply Hother. rewrite Hvl. exact Hz.
    + intros p v k Hp. destruct (Hpaths p v k Hp) as (s & w' & Hin & Hs & Hpw).
      destruct (Heval v k s Hin) as (w'' & Hs' & Hk).
      rewrite Hs in Hs'. injection Hs' as <-.
      exists w'. split; [ exact Hpw | ].
      split; [ exact (Hbound v k s w' Hin Hs) | exact Hk ].
Qed.

(* The [Let]s of [proj_lets] of the fields of [x] run, and bind them as
   the relation asks. *)
Lemma proj_lets_case (vars vars' : env) (x y : variable)
    (fields : unboxed_fields) (w : value) (cs : function_slot)
    (pairs : list (variable * variable * flambda_kind)) (body : expr)
    (conts : cont_env) (S : static_env) (hp : heap) (rcd : read_record) :
  env_rel_f M CH CV vars vars' -> fields_of M x = Some fields ->
  CH x = None -> CV x = None ->
  map (fun '(a, _, _) => a) pairs = leaf_variables fields ->
  y ∉ leaf_variables fields ->
  (∀ (v s : variable) (k : flambda_kind),
     (v, s, k) ∈ pairs ->
     ∃ w' : value,
       eval_named S vars' (Project_value_slot_from cs s (Var y)) = Some w'
       ∧ kind_of_value w' = k) ->
  (∀ (p : list field) (v : variable) (k : flambda_kind),
     upath Value (Unboxed fields) p v k ->
     ∃ (s : variable) (w' : value),
       (v, s, k) ∈ pairs
       ∧ eval_named S vars' (Project_value_slot_from cs s (Var y)) = Some w'
       ∧ path_value p w = Some w') ->
  ∃ vars1 : env,
    run (length pairs) (State (proj_lets cs (Var y) pairs body) vars' conts S
                          hp rcd)
    = Step (State body vars1 conts S hp rcd)
    ∧ env_rel_f M CH CV ((x, w) :: vars) vars1.
Proof.
  intros Hvars Hx Hxc Hxv Hvl Hy Heval Hpaths.
  destruct (proj_lets_run cs y pairs body vars' conts S hp rcd)
    as (vars1 & Hrun & Hother & Hbound).
  - rewrite Hvl. exact (leaves_nodup M M_distinct x fields Hx).
  - rewrite Hvl. exact Hy.
  - exact Heval.
  - exists vars1. split; [ exact Hrun | ].
    apply (env_rel_f_bind_fields vars vars' vars1 x fields w M_distinct Hvars
             Hx Hxc Hxv).
    + intros z Hz. apply Hother. rewrite Hvl. exact Hz.
    + intros p v k Hp. destruct (Hpaths p v k Hp) as (s & w' & Hin & Hs & Hpw).
      destruct (Heval v s k Hin) as (w'' & Hs' & Hk).
      rewrite Hs in Hs'. injection Hs' as <-.
      exists w'. split; [ exact Hpw | ].
      split; [ exact (Hbound v s k w' Hin Hs) | exact Hk ].
Qed.

(* ======================================================================== *)
(* Shapes of related terms                                                  *)
(* ======================================================================== *)

Lemma code_free_conts (c : code) :
  free_continuations_of_code c
  = without [code_return_continuation c; code_exn_continuation c]
      (free_continuations_of_expr (code_body c)).
Proof. destruct c. reflexivity. Qed.

(* A free continuation of the second term is one of the first or dead;
   the second binds statics only where the first does. *)
Definition fc_below (D : list continuation) (l l' : list continuation)
    : Prop :=
  ∀ k : continuation, k ∈ l' -> k ∈ l ∨ k ∈ D.

Lemma orb_impl (a b a' b' : bool) :
  (a' = true -> a = true) -> (b' = true -> b = true) ->
  a' || b' = true -> a || b = true.
Proof.
  intros Ha Hb H. apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact (Ha H) | right; exact (Hb H) ].
Qed.

Lemma rv_shape :
  (∀ (D : list continuation) (p q : expr),
     rv M CH CS RCH W REM CV KS DK D p q ->
     fc_below D (free_continuations_of_expr p) (free_continuations_of_expr q)
     ∧ (binds_statics q = true -> binds_statics p = true))
  ∧ (∀ (D : list continuation)
       (hs hs' : list (continuation * continuation_handler)),
       rv_handlers M CH CS RCH W REM CV KS DK D hs hs' ->
       map fst hs = map fst hs'
       ∧ fc_below D
           (flat_map (fun '(_, h) => free_continuations_of_handler h) hs)
           (flat_map (fun '(_, h) => free_continuations_of_handler h) hs')
       ∧ (handlers_bind_statics hs' = true ->
          handlers_bind_statics hs = true))
  ∧ (∀ bs bs' : list static_binding,
       rv_bindings M CH CS RCH W REM CV KS DK bs bs' ->
       incl (flat_map free_continuations_of_binding bs')
         (flat_map free_continuations_of_binding bs)
       ∧ (existsb binding_binds bs' = true ->
          existsb binding_binds bs = true)).
Proof.
  apply (rv_comb M CH CS RCH W REM CV KS DK
    (fun D p q _ =>
       fc_below D (free_continuations_of_expr p) (free_continuations_of_expr q)
       ∧ (binds_statics q = true -> binds_statics p = true))
    (fun D hs hs' _ =>
       map fst hs = map fst hs'
       ∧ fc_below D
           (flat_map (fun '(_, h) => free_continuations_of_handler h) hs)
           (flat_map (fun '(_, h) => free_continuations_of_handler h) hs')
       ∧ (handlers_bind_statics hs' = true ->
          handlers_bind_statics hs = true))
    (fun bs bs' _ =>
       incl (flat_map free_continuations_of_binding bs')
         (flat_map free_continuations_of_binding bs)
       ∧ (existsb binding_binds bs' = true ->
          existsb binding_binds bs = true)));
    intros; repeat match goal with
                   | H : _ ∧ _ |- _ => destruct H
                   end;
    unfold fc_below in *.
  (* The [Let]s of both, and the reads of new slots. *)
  1, 2, 6, 7, 8: cbn [free_continuations_of_expr binds_statics];
    split; assumption.
  (* The [Let]s that the unboxing makes. *)
  1: destruct (lets_free_continuations (concat ls) body') as [H1 H2].
  2, 3: destruct (lets_free_continuations (pairs_lets pairs) body')
          as [H1 H2].
  4: destruct (proj_lets_free (current_slot r) (Var y) pairs body')
       as [H1 H2].
  1, 2, 3, 4: cbn [free_continuations_of_expr binds_statics];
    rewrite H1, H2; split; assumption.
  (* [Let_static]. *)
  - cbn [free_continuations_of_expr binds_statics].
    split; [ | apply orb_impl; assumption ].
    intros k0 Hk0. apply in_app_or in Hk0 as [Hk0 | Hk0].
    + left. apply in_or_app. left. auto.
    + match goal with
      | H : ∀ k, k ∈ free_continuations_of_expr body' -> _ |- _ =>
        destruct (H k0 Hk0) as [Hk1 | Hk1]
      end; [ left; apply in_or_app; right; exact Hk1 | right; exact Hk1 ].
  (* [Let_cont]. *)
  - cbn [free_continuations_of_expr binds_statics free_continuations_of_handler
         handler_binds_statics].
    split; [ | apply orb_impl; assumption ].
    intros k0 Hk0. apply in_app_or in Hk0 as [Hk0 | Hk0].
    + match goal with
      | H : ∀ k, k ∈ free_continuations_of_expr h' -> _ |- _ =>
        destruct (H k0 Hk0) as [Hk1 | Hk1]
      end; [ left; apply in_or_app; left; exact Hk1 | right; exact Hk1 ].
    + apply in_without_iff in Hk0 as [Hk0 Hnk].
      match goal with
      | H : ∀ k, k ∈ free_continuations_of_expr body' -> _ |- _ =>
        destruct (H k0 Hk0) as [Hk1 | Hk1]
      end.
      * left. apply in_or_app. right. apply in_without_iff.
        split; assumption.
      * right. apply in_without_iff in Hk1 as [Hk1 _]. exact Hk1.
  - cbn [free_continuations_of_expr binds_statics].
    split.
    + intros k0 Hk0. apply in_without_iff in Hk0 as [Hk0 Hnk].
      match goal with
      | H : map fst hs = map fst hs' |- _ => rewrite <- H in Hnk
      end.
      apply in_app_or in Hk0 as [Hk0 | Hk0];
        match goal with
        | H : ∀ k, k ∈ ?l -> _ , Hk : k0 ∈ ?l |- _ =>
          destruct (H k0 Hk) as [Hk1 | Hk1]
        end;
        try (right; apply in_without_iff in Hk1 as [Hk1 _]; exact Hk1);
        left; apply in_without_iff; (split; [ | exact Hnk ]);
        apply in_or_app; [ left | right ]; exact Hk1.
    + apply orb_impl; [ | assumption ].
      unfold handlers_bind_statics in *. assumption.
  (* The others are the same in both. *)
  - split; [ intros k0 Hk0; left; exact Hk0 | intros Hb; exact Hb ].
  - split; [ intros k0 Hk0; left; exact Hk0 | intros Hb; exact Hb ].
  - split; [ intros k0 Hk0; left; exact Hk0 | intros Hb; exact Hb ].
  - split; [ intros k0 Hk0; left; exact Hk0 | intros Hb; exact Hb ].
  - split; [ intros k0 Hk0; left; exact Hk0 | intros Hb; exact Hb ].
  (* The calls of code that never returns. *)
  - cbn [free_continuations_of_expr binds_statics ap_continuation
         ap_exn_continuation with_continuation].
    split; [ | intros Hb; discriminate Hb ].
    intros k0 [<- | [<- | []]]; [ right; assumption | ].
    left. right. left. reflexivity.
  - cbn [free_continuations_of_expr binds_statics ap_continuation
         ap_exn_continuation with_continuation free_continuations_of_handler
         handler_binds_statics app].
    split; [ | intros Hb; discriminate Hb ].
    intros k0 Hk0. apply in_without_iff in Hk0 as [Hk0 Hnk].
    destruct Hk0 as [<- | [<- | []]];
      [ exfalso; apply Hnk; left; reflexivity | ].
    left. right. left. reflexivity.
  - cbn [free_continuations_of_expr binds_statics ap_continuation
         ap_exn_continuation with_continuation free_continuations_of_handler
         handler_binds_statics app].
    split; [ | intros Hb; discriminate Hb ].
    intros k0 Hk0. apply in_without_iff in Hk0 as [Hk0 Hnk].
    destruct Hk0 as [<- | [<- | []]];
      [ exfalso; apply Hnk; left; reflexivity | ].
    left. apply in_or_app. right. apply in_without_iff.
    split; [ right; left; reflexivity | ].
    intros [Heq | []]. auto.
  (* A handler that only the first run binds. *)
  - cbn [free_continuations_of_expr binds_statics].
    split; [ | intros Hb; apply orb_true_iff; right; auto ].
    intros k0 Hk0.
    match goal with
    | H : ∀ k1, k1 ∈ free_continuations_of_expr body' -> _ |- _ =>
      destruct (H k0 Hk0) as [Hk1 | [Hk1 | Hk1]]
    end.
    + left. apply in_or_app. right. apply in_without_iff.
      split; [ exact Hk1 | ]. intros [Heq | []]. subst k0. contradiction.
    + subst k0. contradiction.
    + right. exact Hk1.
  (* A call through a wrapper of each run. *)
  - cbn [free_continuations_of_expr binds_statics ap_continuation
         ap_exn_continuation with_continuation with_args
         free_continuations_of_handler handler_binds_statics wrapper_body
         ac_continuation app].
    split; [ | intros Hb; discriminate Hb ].
    intros k0 [<- | Hk0]; [ left; left; reflexivity | ].
    apply in_without_iff in Hk0 as [Hk0 Hnk].
    destruct Hk0 as [<- | [<- | []]];
      [ exfalso; apply Hnk; left; reflexivity | ].
    left. right. apply in_without_iff.
    split; [ right; left; reflexivity | ].
    intros [Heq | []]. auto.
  (* A call that may over-apply. *)
  - split; [ intros k0 Hk0; left; exact Hk0 | intros Hb; exact Hb ].
  (* The [Let]s of carriers. *)
  - cbn [free_continuations_of_expr binds_statics]; split; assumption.
  - cbn [free_continuations_of_expr binds_statics]; split; assumption.
  - cbn [free_continuations_of_expr binds_statics]; split; assumption.

  (* Handlers. *)
  - split; [ reflexivity | ].
    split; [ intros k0 [] | intros Hb; exact Hb ].

  - cbn [map fst flat_map handlers_bind_statics existsb].
    split; [ f_equal; assumption | ].
    split.
    + intros k0 Hk0. cbn [free_continuations_of_handler] in Hk0 |- *.
      apply in_app_or in Hk0 as [Hk0 | Hk0];
        match goal with
        | H : ∀ k, k ∈ ?l -> _ , Hk : k0 ∈ ?l |- _ =>
          destruct (H k0 Hk) as [Hk1 | Hk1]
        end;
        try (right; exact Hk1); left; apply in_or_app;
        [ left | right ]; exact Hk1.
    + unfold handlers_bind_statics in *. cbn [existsb].
      apply orb_impl; assumption.
  (* Bindings. *)
  - split; [ intros k0 []| intros Hb; exact Hb ].
  - cbn [flat_map existsb].
    split; [ apply incl_app_app; [ apply incl_refl | assumption ] | ].
    apply orb_impl; [ intros Hb; exact Hb | assumption ].
  - cbn [flat_map existsb free_continuations_of_binding binding_binds].
    split; assumption.
  - change (flat_map free_continuations_of_binding (Bind_code id c :: bs))
      with (free_continuations_of_code c
            ++ flat_map free_continuations_of_binding bs).
    change (flat_map free_continuations_of_binding (Bind_code id c' :: bs'))
      with (free_continuations_of_code c'
            ++ flat_map free_continuations_of_binding bs').
    cbn [existsb binding_binds orb].
    split; [ | intros Hb; reflexivity ].
    rewrite !code_free_conts.
    match goal with
    | H : code_frame _ _ _ _ _ _ _ |- _ =>
      destruct H as (_ & _ & _ & Hret & Hexn & _)
    end.
    rewrite Hret, Hexn. apply incl_app_app; [ | assumption ].
    intros k0 Hk0. apply in_without_iff in Hk0 as [Hk0 Hnk].
    match goal with
    | H : ∀ k, k ∈ free_continuations_of_expr (code_body c') -> _ |- _ =>
      destruct (H k0 Hk0) as [Hk1 | Hk1]
    end.
    + apply in_without_iff. split; assumption.
    + exfalso. apply in_app_or in Hk1 as [Hk1 | Hk1].
      2: { match goal with
           | H : ∀ k, k ∈ free_continuations_of_expr (code_body c') -> k ∉ DK
             |- _ => exact (H k0 Hk0 Hk1)
           end. }
      apply Hnk. unfold code_dead in Hk1.
      destruct (ci_never ci); [ | destruct Hk1 ].
      destruct Hk1 as [<- | []]. left. reflexivity.
Qed.


(* The dead continuations count only where free in the second term. *)
Definition dead_agree (D D' : list continuation) (l : list continuation)
    : Prop :=
  ∀ k : continuation, k ∈ l -> k ∈ D <-> k ∈ D'.

Lemma dead_agree_incl (D D' l l' : list continuation) :
  incl l l' -> dead_agree D D' l' -> dead_agree D D' l.
Proof. intros Hi H k Hk. exact (H k (Hi k Hk)). Qed.

Lemma dead_agree_without (D D' bound l : list continuation) :
  dead_agree D D' (without bound l) ->
  dead_agree (without bound D) (without bound D') l.
Proof.
  intros H k Hk. rewrite !in_without_iff.
  split; intros [Hd Hb]; (split; [ | exact Hb ]);
    apply (H k (proj2 (in_without_iff _ _ _) (conj Hk Hb))); exact Hd.
Qed.

Lemma dead_agree_cons (D D' l : list continuation) (k : continuation) :
  dead_agree D D' l -> dead_agree (k :: D) (k :: D') l.
Proof.
  intros H k0 Hk0. split; intros [He | Hin];
    [ left; exact He | right; exact (proj1 (H k0 Hk0) Hin)
    | left; exact He | right; exact (proj2 (H k0 Hk0) Hin) ].
Qed.

Lemma rv_dead_ext :
  (∀ (D : list continuation) (p q : expr),
     rv M CH CS RCH W REM CV KS DK D p q ->
     ∀ D' : list continuation,
       dead_agree D D' (free_continuations_of_expr q) ->
       rv M CH CS RCH W REM CV KS DK D' p q)
  ∧ (∀ (D : list continuation)
       (hs hs' : list (continuation * continuation_handler)),
       rv_handlers M CH CS RCH W REM CV KS DK D hs hs' ->
       ∀ D' : list continuation,
         dead_agree D D'
           (flat_map (fun '(_, h) => free_continuations_of_handler h) hs') ->
         rv_handlers M CH CS RCH W REM CV KS DK D' hs hs')
  ∧ (∀ bs bs' : list static_binding,
       rv_bindings M CH CS RCH W REM CV KS DK bs bs' -> True).
Proof.
  apply (rv_comb M CH CS RCH W REM CV KS DK
    (fun D p q _ =>
       ∀ D' : list continuation,
         dead_agree D D' (free_continuations_of_expr q) ->
         rv M CH CS RCH W REM CV KS DK D' p q)
    (fun D hs hs' _ =>
       ∀ D' : list continuation,
         dead_agree D D'
           (flat_map (fun '(_, h) => free_continuations_of_handler h) hs') ->
         rv_handlers M CH CS RCH W REM CV KS DK D' hs hs')
    (fun _ _ _ => True)); intros; try exact I.
  (* The [Let]s of both, and the reads of new slots. *)
  1, 2, 6, 7, 8:
    econstructor; try eassumption;
    match goal with
    | IH : ∀ D', dead_agree _ D' _ -> _ |- _ => apply IH
    end;
    assumption.
  (* The [Let]s that the unboxing makes. *)
  1: destruct (lets_free_continuations (concat ls) body') as [H1 _].
  2, 3: destruct (lets_free_continuations (pairs_lets pairs) body')
          as [H1 _].
  4: destruct (proj_lets_free (current_slot r) (Var y) pairs body')
       as [H1 _].
  1, 2, 3, 4:
    econstructor; try eassumption;
    match goal with
    | IH : ∀ D', dead_agree _ D' _ -> _ |- _ => apply IH
    end;
    match goal with
    | H : dead_agree _ _ _ |- _ =>
      cbn [free_continuations_of_expr] in H; rewrite H1 in H; exact H
    end.
  (* [Let_static]. *)
  - match goal with
    | H : dead_agree _ _ _, IH : ∀ D', dead_agree _ D' _ -> _ |- _ =>
      apply rv_static; [ assumption | apply IH ];
      eapply dead_agree_incl; [ | exact H ];
      intros k0 Hk0; apply in_or_app; right; exact Hk0
    end.
  (* [Let_cont]. *)
  - match goal with
    | H : dead_agree _ _ _ |- _ =>
      cbn [free_continuations_of_expr free_continuations_of_handler] in H
    end.
    apply rv_let_cont; [ assumption | | ].
    + match goal with
      | IH : ∀ D', dead_agree D D' (free_continuations_of_expr h') -> _
        |- _ => apply IH
      end.
      eapply dead_agree_incl; [ | eassumption ].
      intros k0 Hk0. apply in_or_app. left. exact Hk0.
    + match goal with
      | IH : ∀ D', dead_agree (without [k] D) D'
                     (free_continuations_of_expr body') -> _ |- _ => apply IH
      end.
      apply dead_agree_without. eapply dead_agree_incl; [ | eassumption ].
      intros k0 Hk0. apply in_or_app. right. exact Hk0.
  - match goal with
    | H : dead_agree _ _ _ |- _ =>
      cbn [free_continuations_of_expr] in H
    end.
    match goal with
    | Hhs : rv_handlers M CH CS RCH W REM CV KS DK _ hs hs' |- _ =>
      pose proof (proj1 (proj1 (proj2 rv_shape) _ _ _ Hhs)) as Hkeys
    end.
    apply rv_let_cont_rec.
    + match goal with
      | IH : ∀ D', dead_agree _ D' (flat_map _ hs') -> _ |- _ => apply IH
      end.
      rewrite Hkeys. apply dead_agree_without.
      eapply dead_agree_incl; [ | eassumption ].
      intros k0 Hk0. apply in_without_iff in Hk0 as [Hk0 Hn].
      apply in_without_iff. split; [ | exact Hn ].
      apply in_or_app. left. exact Hk0.
    + match goal with
      | IH : ∀ D', dead_agree _ D' (free_continuations_of_expr body') -> _
        |- _ => apply IH
      end.
      rewrite Hkeys. apply dead_agree_without.
      eapply dead_agree_incl; [ | eassumption ].
      intros k0 Hk0. apply in_without_iff in Hk0 as [Hk0 Hn].
      apply in_without_iff. split; [ | exact Hn ].
      apply in_or_app. right. exact Hk0.
  (* The others read [D] at continuations free in the second term. *)
  - apply rv_apply_cont; [ assumption | ].
    intros Hin. match goal with
                | H : dead_agree _ _ _ |- _ =>
                  apply (proj2 (H _ (or_introl eq_refl))) in Hin
                end.
    contradiction.
  - apply rv_switch; [ assumption | assumption | ].
    intros arm Harm Hin.
    assert (Hf : ac_continuation (snd arm)
                 ∈ free_continuations_of_expr (Switch scrutinee arms))
      by (cbn [free_continuations_of_expr]; apply in_flat_map;
          exists arm; split; [ exact Harm | left; reflexivity ]).
    match goal with
    | H : dead_agree _ _ _ |- _ => apply (proj2 (H _ Hf)) in Hin
    end.
    match goal with
    | H : ∀ arm, arm ∈ arms -> _ |- _ => exact (H arm Harm Hin)
    end.
  - apply rv_invalid.
  - match goal with
    | H : dead_agree _ _ _ |- _ =>
      cbn [free_continuations_of_expr] in H
    end.
    eapply rv_call; try eassumption.
    + intros Hin. match goal with
                  | H : dead_agree _ _ _ |- _ =>
                    apply (proj2 (H _ (or_introl eq_refl))) in Hin
                  end.
      contradiction.
    + intros Hin. match goal with
                  | H : dead_agree _ _ _ |- _ =>
                    apply (proj2 (H _ (or_intror (or_introl eq_refl)))) in Hin
                  end.
      contradiction.
  - match goal with
    | H : dead_agree _ _ _ |- _ =>
      cbn [free_continuations_of_expr] in H
    end.
    eapply rv_call_ind; try eassumption.
    + intros Hin. match goal with
                  | H : dead_agree _ _ _ |- _ =>
                    apply (proj2 (H _ (or_introl eq_refl))) in Hin
                  end.
      contradiction.
    + intros Hin. match goal with
                  | H : dead_agree _ _ _ |- _ =>
                    apply (proj2 (H _ (or_intror (or_introl eq_refl)))) in Hin
                  end.
      contradiction.
  - match goal with
    | H : dead_agree _ _ _ |- _ =>
      cbn [free_continuations_of_expr with_continuation ap_continuation
           ap_exn_continuation] in H
    end.
    apply rv_call_never; try assumption.
    + match goal with
      | H : dead_agree _ _ _ |- _ =>
        apply (proj1 (H _ (or_introl eq_refl))); assumption
      end.
    + intros Hin. match goal with
                  | H : dead_agree _ _ _ |- _ =>
                    apply (proj2 (H _ (or_intror (or_introl eq_refl)))) in Hin
                  end.
      contradiction.
  - apply rv_call_never_r; try assumption.
    intros Hin.
    match goal with
    | H : dead_agree _ _ (free_continuations_of_expr ?q) |- _ =>
      assert (Hf : ap_exn_continuation ap ∈ free_continuations_of_expr q)
        by (cbn [free_continuations_of_expr free_continuations_of_handler app
                 with_continuation ap_continuation ap_exn_continuation];
            apply in_without_iff; split; [ right; left; reflexivity | ];
            intros [He | []]; auto);
      apply (proj2 (H _ Hf)) in Hin
    end.
    contradiction.
  - apply rv_call_never_wraps; try assumption.
    intros Hin.
    match goal with
    | H : dead_agree _ _ (free_continuations_of_expr ?q) |- _ =>
      assert (Hf : ap_exn_continuation ap ∈ free_continuations_of_expr q)
        by (cbn [free_continuations_of_expr free_continuations_of_handler app
                 with_continuation ap_continuation ap_exn_continuation];
            apply in_without_iff; split; [ right; left; reflexivity | ];
            intros [He | []]; auto);
      apply (proj2 (H _ Hf)) in Hin
    end.
    contradiction.
  - apply rv_let_cont_never; [ assumption | ].
    match goal with
    | IH : ∀ D', dead_agree _ D' _ -> _ |- _ => apply IH
    end.
    apply dead_agree_cons. assumption.
  - match goal with
    | |- rv _ _ _ _ _ _ _ _ _ _
           (Let_cont_non_recursive _ (Handler _ _ (wrapper_body ?k _))
              (Apply (with_continuation ?ap _))) ?q =>
      assert (Hf1 : k ∈ free_continuations_of_expr q)
        by (cbn [free_continuations_of_expr free_continuations_of_handler
                 wrapper_body ac_continuation app]; left; reflexivity);
      assert (Hf2 : ap_exn_continuation ap ∈ free_continuations_of_expr q)
        by (cbn [free_continuations_of_expr free_continuations_of_handler
                 wrapper_body ac_continuation app with_continuation with_args
                 ap_continuation ap_exn_continuation];
            right; apply in_without_iff;
            split; [ right; left; reflexivity | ];
            intros [He | []]; auto)
    end.
    eapply rv_call_wraps; try eassumption.
    + intros Hin.
      match goal with
      | H : dead_agree _ _ _ |- _ => apply (proj2 (H _ Hf1)) in Hin
      end.
      contradiction.
    + intros Hin.
      match goal with
      | H : dead_agree _ _ _ |- _ => apply (proj2 (H _ Hf2)) in Hin
      end.
      contradiction.
  - match goal with
    | H : dead_agree _ _ _ |- _ =>
      cbn [free_continuations_of_expr] in H
    end.
    eapply rv_call_over; try eassumption.
    + intros Hin. match goal with
                  | H : dead_agree _ _ _ |- _ =>
                    apply (proj2 (H _ (or_introl eq_refl))) in Hin
                  end.
      contradiction.
    + intros Hin. match goal with
                  | H : dead_agree _ _ _ |- _ =>
                    apply (proj2 (H _ (or_intror (or_introl eq_refl)))) in Hin
                  end.
      contradiction.
  (* The [Let]s of carriers. *)
  - econstructor; try eassumption;
      match goal with
      | IH : ∀ D', dead_agree _ D' _ -> _ |- _ => apply IH
      end;
      assumption.
  - econstructor; try eassumption;
      match goal with
      | IH : ∀ D', dead_agree _ D' _ -> _ |- _ => apply IH
      end;
      assumption.
  - econstructor; try eassumption;
      match goal with
      | IH : ∀ D', dead_agree _ D' _ -> _ |- _ => apply IH
      end;
      assumption.
  (* Handlers. *)
  - apply rv_handlers_nil.

  - cbn [flat_map free_continuations_of_handler] in *.
    apply rv_handlers_cons; [ assumption | | ].
    + match goal with
      | IH : ∀ D', dead_agree _ D' (free_continuations_of_expr h') -> _
        |- _ => apply IH
      end.
      eapply dead_agree_incl; [ | eassumption ].
      intros k0 Hk0. apply in_or_app. left. exact Hk0.
    + match goal with
      | IH : ∀ D', dead_agree _ D' (flat_map _ hs') -> _ |- _ => apply IH
      end.
      eapply dead_agree_incl; [ | eassumption ].
      intros k0 Hk0. apply in_or_app. right. exact Hk0.
Qed.

(* A continuation not free in the second term may be dead. *)
Lemma rv_dead (D : list continuation) (p q : expr) (k : continuation) :
  rv M CH CS RCH W REM CV KS DK D p q -> k ∉ free_continuations_of_expr q ->
  rv M CH CS RCH W REM CV KS DK (k :: D) p q.
Proof.
  intros H Hk. apply (proj1 rv_dead_ext D p q H). intros k0 Hk0.
  split; [ intros Hin; right; exact Hin | ].
  intros [<- | Hin]; [ contradiction | exact Hin ].
Qed.

(* The same, [k] shadowed before. *)
Lemma rv_dead_shadow (D : list continuation) (p q : expr)
    (k : continuation) :
  rv M CH CS RCH W REM CV KS DK (without [k] D) p q ->
  k ∉ free_continuations_of_expr q ->
  rv M CH CS RCH W REM CV KS DK (k :: D) p q
  ∧ rv M CH CS RCH W REM CV KS DK D p q.
Proof.
  intros H Hk. split; apply (proj1 rv_dead_ext _ p q H); intros k0 Hk0;
    rewrite in_without_iff;
    (assert (Hne : k0 <> k) by (intros ->; contradiction)).
  - split; [ intros [Hin _]; right; exact Hin | ].
    intros [<- | Hin]; [ contradiction | ].
    split; [ exact Hin | intros [He | []]; exact (Hne (eq_sym He)) ].
  - split; [ intros [Hin _]; exact Hin | ].
    intros Hin.
    split; [ exact Hin | intros [He | []]; exact (Hne (eq_sym He)) ].
Qed.

(* ======================================================================== *)
(* Statics and continuations                                                *)
(* ======================================================================== *)

Lemma closure_of_values (S S' : static_env) (v : value) :
  static_values S' = static_values S -> closure_of S' v = closure_of S v.
Proof.
  intros Hv. destruct v; simpl; try reflexivity. rewrite Hv. reflexivity.
Qed.

Lemma lookup_none_keys {A B : Type} (l : list (positive * A))
    (l' : list (positive * B)) (k : positive) :
  map fst l' = map fst l -> lookup k l = None -> lookup k l' = None.
Proof.
  revert l'. induction l as [ | [k0 a] l IH]; intros [ | [k0' b] l'] Hk Hl;
    try discriminate Hk; [ reflexivity | ].
  injection Hk as -> Hk. rewrite lookup_cons in Hl. rewrite lookup_cons.
  destruct (Pos.eqb k k0); [ discriminate Hl | exact (IH l' Hk Hl) ].
Qed.

Lemma bindings_eval_rel (bs bs' : list static_binding) :
  rv_bindings M CH CS RCH W REM CV KS DK bs bs' ->
  ∀ (vars vars' : env) (S S' S1 : static_env),
    env_rel_c M CH vars vars' ->
    statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
    eval_static_bindings vars bs S = Some S1 ->
    ∃ S1' : static_env,
      eval_static_bindings vars' bs' S' = Some S1'
      ∧ statics_rel_v M CH CS RCH W REM CV KS DK S1 S1'.
Proof.
  induction 1 as [ | b bs bs' Hb _ IH | id bs bs' _ IH
                 | id c c' ci bs bs' Hframe Hco Hbody _ _ IH];
    intros vars vars' S S' S1 Hvars (Hval & Hkeys & Hcode) Heval.
  - simpl in Heval. injection Heval as <-. exists S'.
    split; [ reflexivity | split; [ exact Hval | split; assumption ] ].
  - destruct b as [ | | sym [ | | tag fields | | | ]]; simpl in Hb;
      try discriminate Hb.
    simpl in Heval |- *. rewrite Hval.
    destruct (lookup sym (static_values S)); [ discriminate Heval | ].
    simpl in Heval |- *.
    rewrite <- (plain_simples_eval M vars vars' fields (proj1 Hvars) Hb).
    destruct (eval_simples vars fields) as [vs | ]; [ | discriminate Heval ].
    simpl in Heval |- *.
    refine (IH vars vars' _
              (Static_env (static_code S')
                 ((sym, Static_block tag vs) :: static_values S))
              S1 Hvars _ Heval).
    split; [ reflexivity | ].
    split; [ exact Hkeys | exact Hcode ].
  - simpl in Heval |- *.
    exact (IH vars vars' S S' S1 Hvars (conj Hval (conj Hkeys Hcode)) Heval).
  - simpl in Heval |- *.
    destruct (lookup id (static_code S)) eqn:Hl; [ discriminate Heval | ].
    rewrite (lookup_none_keys _ _ id Hkeys Hl).
    refine (IH vars vars' _
              (Static_env ((id, c') :: static_code S') (static_values S'))
              S1 Hvars _ Heval).
    split; [ exact Hval | split ].
    + simpl. rewrite Hkeys. reflexivity.
    + intros id0 c0 Hc0. cbn [static_code] in Hc0 |- *.
      rewrite lookup_cons in Hc0. rewrite lookup_cons.
      destruct (Pos.eqb id0 id) eqn:Hid.
      * apply Pos.eqb_eq in Hid. subst id0.
        injection Hc0 as <-. exists c'. split; [ reflexivity | ].
        exists ci. split; [ assumption | split; assumption ].

      * exact (Hcode id0 c0 Hc0).
Qed.

Lemma resolve_rel (D : list continuation) (conts conts' : cont_env)
    (k : continuation) :
  conts_rel_v M CH CS RCH W REM CV KS DK D conts conts' -> k ∉ D ->
  cont_rel_v M CH CS RCH W REM CV KS DK (KS k) (resolve k conts)
    (resolve k conts').

Proof. intros H Hk. exact (H k Hk). Qed.

Lemma lookup_rec_closures (all hs : list (continuation * continuation_handler))
    (vars : env) (conts : cont_env) (k : continuation) :
  lookup k (map (fun '(k0, h) => (k0, Closure h vars conts all)) hs)
  = option_map (fun h => Closure h vars conts all) (lookup k hs).
Proof.
  induction hs as [ | [k0 h] hs IH]; [ reflexivity | ]. cbn [map].
  rewrite !lookup_cons. destruct (Pos.eqb k k0); [ reflexivity | exact IH ].
Qed.

Lemma resolve_rec (hs : list (continuation * continuation_handler))
    (vars : env) (conts : cont_env) (k : continuation) :
  resolve k (rec_closures hs vars conts ++ conts)
  = match lookup k hs with
    | Some h => Closure h vars conts hs
    | None => resolve k conts
    end.
Proof.
  unfold resolve, rec_closures. rewrite lookup_app, lookup_rec_closures.
  destruct (lookup k hs); reflexivity.
Qed.

Lemma rv_handlers_lookup (D : list continuation)
    (hs hs' : list (continuation * continuation_handler)) (k : continuation) :
  rv_handlers M CH CS RCH W REM CV KS DK D hs hs' ->
  match lookup k hs, lookup k hs' with
  | Some (Handler ps md h), Some (Handler ps' md' h') =>
    ps' = ps ∧ md' = md ∧ params_fit M CV (KS k) ps
    ∧ rv M CH CS RCH W REM CV KS DK D h h'
  | None, None => True
  | _, _ => False
  end.
Proof.
  induction 1 as [ | D k0 ps md h h' hs hs' Hps Hh _ IH]; [ exact I | ].
  rewrite !lookup_cons. destruct (Pos.eqb k k0) eqn:Ek; [ | exact IH ].
  apply Pos.eqb_eq in Ek. subst k0.
  split; [ reflexivity | split; [ reflexivity | split; assumption ] ].
Qed.

Lemma rec_closures_rel (D : list continuation)
    (handlers handlers' : list (continuation * continuation_handler))
    (vars vars' : env) (conts conts' : cont_env) :
  rv_handlers M CH CS RCH W REM CV KS DK (without (map fst handlers) D) handlers
    handlers' ->
  env_rel_f M CH CV vars vars' ->
  conts_rel_v M CH CS RCH W REM CV KS DK D conts conts' ->
  conts_rel_v M CH CS RCH W REM CV KS DK (without (map fst handlers) D)
    (rec_closures handlers vars conts ++ conts)
    (rec_closures handlers' vars' conts' ++ conts').
Proof.
  intros Hh Hvars Hconts k Hk. rewrite !resolve_rec.
  pose proof (rv_handlers_lookup _ _ _ k Hh) as Hl.
  destruct (lookup k handlers) as [[ps md h] | ] eqn:E1,
    (lookup k handlers') as [[ps' md' h'] | ] eqn:E2; try contradiction.
  - destruct Hl as (-> & -> & Hps & Hhr).
    exact (cont_rel_v_closure M CH CS RCH W REM CV KS DK (KS k) D ps md h h'
             vars vars' conts conts' handlers handlers' Hps Hhr Hvars Hconts
             Hh).

  - apply Hconts. intros HkD. apply Hk. apply in_without_iff.
    split; [ exact HkD | ]. intros Hin.
    exact (lookup_keys k handlers Hin E1).
Qed.

Lemma bind_params_rel (ps : list variable) :
  ∀ (vs : list value) (vars vars' hv : env),
    forallb (plain_variable M) ps = true -> env_rel_c M CH vars vars' ->
    bind_params ps vs vars = Some hv ->
    ∃ hv' : env, bind_params ps vs vars' = Some hv' ∧ env_rel_c M CH hv hv'.
Proof.
  induction ps as [ | p ps IH]; intros [ | v vs] vars vars' hv Hps Hvars Hb;
    try discriminate Hb.
  - simpl in Hb |- *. injection Hb as <-. exists vars'.
    split; [ reflexivity | exact Hvars ].
  - simpl in Hps, Hb |- *. apply andb_true_iff in Hps as [Hp Hps].
    exact (IH vs _ _ hv Hps (env_rel_c_bind vars vars' p v Hvars Hp) Hb).
Qed.

Lemma with_args_same (ap : apply_expr) :
  with_args ap (ap_args ap) (ap_args_arity ap) = ap.
Proof. destruct ap. reflexivity. Qed.

Lemma env_rel_2 (vars vars' : env) :
  env_rel M vars vars' -> CSP.env_rel2 M [] vars vars'.
Proof.
  intros [Hp Hf]. split; [ | exact Hf ].
  intros z Hz. apply Hp. unfold CSP.plain2 in Hz.
  change (among z []) with false in Hz. cbn [negb] in Hz.
  rewrite andb_true_r in Hz. exact Hz.
Qed.

Lemma env_rel_of_2 (vars vars' : env) :
  CSP.env_rel2 M [] vars vars' -> env_rel M vars vars'.
Proof.
  intros [Hp Hf]. split; [ | exact Hf ].
  intros z Hz. apply Hp. unfold CSP.plain2.
  change (among z []) with false. cbn [negb].
  rewrite andb_true_r. exact Hz.
Qed.

(* The parameters of the second run: those of the first, or variables of
   fields. *)
Lemma params_rel2_vars (sh : list CSP.pshape)
    (pk pk' : list (variable * flambda_kind)) :
  CSP.params_rel2 M [] sh pk pk' ->
  ∀ z : variable, z ∈ map fst pk' ->
    z ∈ map fst pk ∨ among z (field_variables M) = true.
Proof.
  induction 1 as [ | sh p kind ps ps' _ _ IH | sh p kind ps ps' _ _ _ _ IH
                 | sh p fields ps ps' Hp _ _ IH];
    intros z Hz; cbn [map] in Hz |- *.
  - destruct Hz.
  - destruct Hz as [<- | Hz]; [ left; left; reflexivity | ].
    destruct (IH z Hz) as [H | H]; [ left; right; exact H | right; exact H ].
  - destruct Hz as [<- | Hz]; [ left; left; reflexivity | ].
    destruct (IH z Hz) as [H | H]; [ left; right; exact H | right; exact H ].
  - rewrite map_app in Hz. apply in_app_or in Hz as [Hz | Hz].
    + right. apply among_In. exact (field_variables_in M p fields z Hp Hz).
    + destruct (IH z Hz) as [H | H]; [ left; right; exact H | right; exact H ].
Qed.

(* Values related at the shapes of parameters, given to the parameters
   of the two runs, none changed, bind them as [env_rel_c] asks. *)
Lemma bind_vrel_c (sh : list CSP.pshape) (vs vs' : list value)
    (pk pk' : list (variable * flambda_kind)) (cv cv' hv : env) :
  CSP.vrel sh vs vs' -> CSP.params_rel2 M [] sh pk pk' ->
  env_rel_c M CH cv cv' -> (∀ p : variable, p ∈ map fst pk -> CH p = None) ->
  bind_params (map fst pk) vs cv = Some hv ->
  ∃ hv' : env,
    bind_params (map fst pk') vs' cv' = Some hv' ∧ env_rel_c M CH hv hv'.
Proof.
  intros Hv Hpk [Hrel Hch] Hnc Hb.
  destruct (CSP.bind_vrel M M_distinct [] sh vs vs' Hv pk pk' cv cv' hv Hpk
              (env_rel_2 cv cv' Hrel) Hb)
    as (hv' & Hb' & Hrel').
  exists hv'. split; [ exact Hb' | ].
  split; [ exact (env_rel_of_2 hv hv' Hrel') | ].
  intros x r w Hx Hl.
  assert (Hn : x ∉ map fst pk)
    by (intros Hin; rewrite (Hnc x Hin) in Hx; discriminate Hx).
  assert (Hn' : x ∉ map fst pk').
  { intros Hin. destruct (params_rel2_vars sh pk pk' Hpk x Hin) as [H | H];
      [ exact (Hn H) | ].
    rewrite (CH_fresh x r Hx) in H. discriminate H. }
  rewrite (CSP.bind_params_other _ vs cv hv x Hb Hn) in Hl.
  rewrite (CSP.bind_params_other _ vs' cv' hv' x Hb' Hn').
  exact (Hch x r w Hx Hl).
Qed.

Lemma params_frame_plain (ci : code_info) (c c' : code) :
  plain_shapes (ci_params ci) = true -> params_frame M CH ci c c' ->
  code_params c' = code_params c
  ∧ code_params_arity c' = code_params_arity c
  ∧ forallb (plain_variable M) (code_params c) = true
  ∧ code_params_subkinds c' = code_params_subkinds c.
Proof. intros Hp H. unfold params_frame in H. rewrite Hp in H. exact H. Qed.

Lemma env_rel_c_cw (vars vars' : env) :
  env_rel_c M CH vars vars' -> env_rel_cw M CH W vars vars'.
Proof.
  intros [[Hplain _] Hch]. split.
  - intros z _ Hz. exact (Hplain z Hz).
  - intros x r w _ Hr Hl. exact (Hch x r w Hr Hl).
Qed.

(* Within the wrappers of a call, of parameters of [W], the environments
   are related at the other names. *)
Lemma env_rel_cw_bind (cps wps : list variable) (vs : list value)
    (cvars wvars hv hv' : env) :
  env_rel_c M CH cvars wvars -> (∀ z : variable, z ∈ cps ++ wps -> W z) ->
  bind_params cps vs cvars = Some hv -> bind_params wps vs wvars = Some hv' ->
  env_rel_cw M CH W hv hv'.
Proof.
  intros [[Hplain _] Hch] HW Hb Hb'.
  assert (Hc : ∀ z : variable, ~ W z -> lookup z hv = lookup z cvars).
  { intros z Hz. apply (CSP.bind_params_other cps vs cvars hv z Hb).
    intros Hin. apply Hz, HW, in_or_app. left. exact Hin. }
  assert (Hw : ∀ z : variable, ~ W z -> lookup z hv' = lookup z wvars).
  { intros z Hz. apply (CSP.bind_params_other wps vs wvars hv' z Hb').
    intros Hin. apply Hz, HW, in_or_app. right. exact Hin. }
  split.
  - intros z Hz Hp. rewrite (Hc z Hz), (Hw z Hz). exact (Hplain z Hp).
  - intros x r w Hx Hr Hl. rewrite (Hc x Hx) in Hl. rewrite (Hw x Hx).
    exact (Hch x r w Hr Hl).
Qed.



(* ======================================================================== *)
(* The simulation                                                           *)
(* ======================================================================== *)

Lemma named_plain_exec_c (S S' : static_env) (hp : heap) (rcd : read_record)
    (vars vars' : env) (d : named) :
  static_values S' = static_values S -> env_rel M vars vars' ->
  FlambdaReaperUnboxingRefinesProofs.named_plain M d = true ->
  exec_named S hp rcd vars d = exec_named S' hp rcd vars' d.
Proof.
  intros Hst Hrel Hd.
  destruct d as [s | p args | | | | | ]; simpl in Hd; try discriminate Hd.
  - simpl. rewrite (plain_simple_eval M vars vars' s Hrel Hd). reflexivity.
  - rewrite (exec_named_static_values S S' hp rcd vars p args)
      by (intros vs0 sym _ _; rewrite Hst; reflexivity).
    simpl. rewrite (plain_simples_eval M vars vars' args Hrel Hd).
    reflexivity.
Qed.

Lemma plain_slots_eval (vars vars' : env) (vs : list (value_slot * simple)) :
  env_rel M vars vars' ->
  forallb (fun ws => plain_simple M (snd ws)) vs = true ->
  eval_value_slots vars vs = eval_value_slots vars' vs.
Proof.
  intros Hrel. induction vs as [ | [w s] vs IH]; simpl; [ reflexivity | ].
  intros H. apply andb_true_iff in H as [Hs H].
  rewrite (plain_simple_eval M vars vars' s Hrel Hs), (IH H). reflexivity.
Qed.

Lemma slot_read_var (S : static_env) (vars : env) (d : named) (w : value_slot)
    (s : simple) (r0 : value) :
  slot_read d = Some (w, s) -> eval_named S vars d = Some r0 ->
  ∃ v : value, eval_simple vars s = Some v.
Proof.
  intros Hd Hev.
  destruct d as [ | | | | w0 s0 | fs w0 s0 | ]; try discriminate Hd;
    cbn [slot_read] in Hd; injection Hd as -> ->; cbn [eval_named] in Hev;
    destruct (eval_simple vars s) as [v | ]; try discriminate Hev;
    exists v; reflexivity.
Qed.

Lemma slot_read_not_heap (d : named) (w : value_slot) (s : simple) :
  slot_read d = Some (w, s) ->
  ∀ (q : heap_primitive) (args : list simple), d <> Prim (Heap q) args.
Proof. intros H q args ->. discriminate H. Qed.

Lemma slot_read_const (S : static_env) (vars : env) (d : named)
    (w : value_slot) (c : const) :
  slot_read d = Some (w, Const c) -> eval_named S vars d = None.
Proof.
  intros Hd. destruct d as [ | | | | w0 s0 | fs w0 s0 | ]; try discriminate Hd;
    cbn [slot_read] in Hd; injection Hd as -> ->; reflexivity.
Qed.

Lemma eval_proj_from (S : static_env) (vars : env) (cs : function_slot)
    (sl : value_slot) (y : variable) (v : value) :
  lookup y vars = Some v ->
  eval_named S vars (Project_value_slot_from cs sl (Var y))
  = project_value_slot S cs sl v.
Proof. intros H. cbn [eval_named eval_simple]. rewrite H. reflexivity. Qed.

Lemma exec_named_proj (S : static_env) (hp : heap) (rd : read_record)
    (vars : env) (cs : function_slot) (sl : value_slot) (y : simple) :
  exec_named S hp rd vars (Project_value_slot_from cs sl y)
  = match eval_named S vars (Project_value_slot_from cs sl y) with
    | Some v => Some (v, hp, rd)
    | None => None
    end.
Proof. reflexivity. Qed.

Lemma find_arm_in (i : Z) (arms : list (Z * apply_cont)) (ac : apply_cont) :
  find_arm i arms = Some ac -> ∃ d : Z, (d, ac) ∈ arms.
Proof.
  induction arms as [ | [d ac0] arms IH]; intros H; [ discriminate H | ].
  simpl in H. destruct (Z.eqb i d).
  - injection H as <-. exists d. left. reflexivity.
  - destruct (IH H) as (d' & Hin). exists d'. right. exact Hin.
Qed.

(* The values of a callee and of the [my_closure] of the code it calls:
   the same, or, for changed ones, closures related. *)
Definition class_rel (o : option closure_repr) (v v' : value) : Prop :=
  match o with
  | None => v' = v
  | Some r => crel_exact r v v'
  end.

Lemma closure_of_class (o : option closure_repr) (S S' : static_env)
    (v v' : value) (code : code_id) (sl : list (value_slot * value)) :
  class_rel o v v' -> static_values S' = static_values S ->
  closure_of S v = Some (code, sl) ->
  ∃ sl' : list (value_slot * value), closure_of S' v' = Some (code, sl').
Proof.
  intros Hrel Hst Hc. destruct o as [r | ]; cbn [class_rel] in Hrel.
  - destruct Hrel as [(decls & vs & vs' & -> & -> & Hdecls & _) _].
    cbn in Hc |- *. rewrite Hdecls.
    destruct (lookup (cr_current r) decls) as [code' | ];
      [ | discriminate Hc ].
    cbn in Hc |- *. injection Hc as <- _. exists vs'. reflexivity.
  - subst v'. exists sl. rewrite (closure_of_values S S' v Hst). exact Hc.
Qed.

Lemma callee_eval (ci : code_info) (s : simple) (vars vars' : env)
    (v : value) :
  env_rel_c M CH vars vars' -> callee_ok M CH ci s ->
  eval_simple vars s = Some v ->
  ∃ v' : value,
    eval_simple vars' s = Some v' ∧ class_rel (ci_my_closure ci) v v'.
Proof.
  intros [Hrel Hch] Hok Hv. unfold callee_ok in Hok.
  destruct (ci_my_closure ci) as [r | ]; cbn [class_rel].
  - destruct Hok as (f & -> & Hf). simpl in Hv |- *.
    exact (Hch f r v Hf Hv).
  - exists v. rewrite <- (plain_simple_eval M vars vars' s Hrel Hok).
    split; [ exact Hv | reflexivity ].
Qed.

Lemma my_closure_env (ci : code_info) (z : variable) (v v' : value) :
  my_closure_ok M CH ci z -> class_rel (ci_my_closure ci) v v' ->
  env_rel_c M CH [(z, v)] [(z, v')].
Proof.
  unfold my_closure_ok. destruct (ci_my_closure ci) as [r | ];
    cbn [class_rel]; intros Hz Hrel.
  - exact (env_rel_c_bind_changed [] [] z r v v' env_rel_c_empty Hz Hrel).
  - subst v'. exact (env_rel_c_bind [] [] z v env_rel_c_empty Hz).
Qed.

Lemma without_nil (l : list continuation) : without [] l = l.
Proof.
  unfold without. induction l as [ | a l IH]; [ reflexivity | ].
  cbn [filter]. rewrite IH. reflexivity.
Qed.

Lemma with_continuation_same (ap : apply_expr) :
  with_continuation ap (ap_continuation ap) = ap.
Proof. destruct ap. reflexivity. Qed.

Lemma resolve_other (k k0 : continuation) (c : cont_value)
    (conts : cont_env) :
  k <> k0 -> resolve k ((k0, c) :: conts) = resolve k conts.
Proof.
  intros Hk. unfold resolve. rewrite lookup_cons.
  rewrite (proj2 (Pos.eqb_neq k k0) Hk). reflexivity.
Qed.

Lemma run_two (t t1 t2 : state) :
  step t = Step t1 -> step t1 = Step t2 -> run 2 t = Step t2.
Proof.
  intros H1 H2.
  change (run 2 t) with (match step t with Step s' => run 1 s' | r => r end).
  rewrite H1.
  change (run 1 t1) with (match step t1 with Step s' => run 0 s' | r => r end).
  rewrite H2. reflexivity.
Qed.

(* A full call of the code [id] in both runs, its [my_closure] given
   values of its class, the arguments of the second run those of the
   first at the shapes of the parameters of the code: both runs enter
   related code, the frames given as they are. *)
Lemma call_code_entered_u (id : code_id) (ci : code_info) (cc cc' : code)
    (c1 c2 : value) (vs vs' : list value) (aa aa' rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rcd : read_record) :
  code_frame M CH CS id cc cc' ci ->
  code_carriers_ok CV KS cc ->
  rv M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK) (code_body cc)
    (code_body cc') ->
  class_rel (ci_my_closure ci) c1 c2 -> static_values S' = static_values S ->
  (if plain_shapes (ci_params ci) then vs' = vs ∧ aa' = aa
   else
     CSP.vrel (ci_params ci) vs vs' ∧ aa' = ci_params_arity ci
     ∧ CSP.shape_kinds (ci_params ci) (unarize aa)
       = unarize (ci_params_arity ci)) ->
  match call_code c1 cc vs aa rta r x S empty_heap rcd with
  | Undefined => True
  | Exit _ _ _ _ => False
  | Step s1 =>
    ∃ hv hv' : env,
      s1 = State (code_body cc) hv
             [(code_return_continuation cc, r);
              (code_exn_continuation cc, x)]
             S empty_heap rcd
      ∧ call_code c2 cc' vs' aa' rta r' x' S' empty_heap rcd
        = Step (State (code_body cc') hv'
                  [(code_return_continuation cc, r');
                   (code_exn_continuation cc, x')]
                  S' empty_heap rcd)
      ∧ env_rel_f M CH CV hv hv'
  end.
Proof.
  intros Hframe (_ & _ & Hpcv & Hmcv) Hcbody Hcl Hsv Hargs.
  destruct Hframe as (_ & Hpf & Hmc & Hret & Hexn & Hra & _ & _ & _ & Hmcok).
  unfold call_code.
  destruct (binds_statics (code_body cc)) eqn:Hbs; [ exact I | ].
  assert (Hbs' : binds_statics (code_body cc') = false).
  { destruct (binds_statics (code_body cc')) eqn:E; [ | reflexivity ].
    rewrite (proj2 (proj1 rv_shape _ _ _ Hcbody) E) in Hbs.
    discriminate Hbs. }
  rewrite Hbs', Hra.
  unfold params_frame in Hpf.
  destruct (plain_shapes (ci_params ci)).
  - destruct Hargs as [-> ->]. destruct Hpf as (Hps & Hpa & Hplain & Hsk').
    rewrite Hpa.
    match goal with
    | |- context [if negb ?t then Undefined else _] =>
      destruct t eqn:Htest
    end; cbn [negb]; [ | exact I ].
    rewrite Hsk', (values_of_subkinds_same_values S' S vs _ Hsv).
    destruct (values_of_subkinds S vs (code_params_subkinds cc)) eqn:Hsk;
      cbn [negb]; [ | exact I ].
    destruct (bind_params (code_params cc) vs [(code_my_closure cc, c1)])
      as [hv | ] eqn:Hb; [ | exact I ].
    destruct (bind_params_rel (code_params cc) vs [(code_my_closure cc, c1)]
                [(code_my_closure cc, c2)] hv Hplain
                (my_closure_env ci (code_my_closure cc) c1 c2 Hmcok Hcl) Hb)
      as (hv' & Hb' & Hrel).
    exists hv, hv'. split; [ reflexivity | split ].
    2: { split; [ exact Hrel | ].
         exact (car_rel_code_env CV _ vs _ c1 hv hv' Hpcv Hmcv Hb). }
    rewrite Hps, Hmc, Hb', Hret, Hexn. reflexivity.
  - destruct Hargs as (Hv & -> & Hsh).
    destruct Hpf as (Hnd & Hnc & (sh & pk & pk' & Hpk & Hpk' & Hrel2 & Hfits)
                     & Hpa & _ & Hka & Hsks).
    rewrite Hpa.
    destruct (kinds_eqb (map kind_of_value vs) (unarize aa)) eqn:Hk;
      cbn [andb negb]; [ | exact I ].
    destruct (kinds_per_parameter_eqb (unarize_per_parameter aa)
                (unarize_per_parameter (code_params_arity cc))) eqn:Hkp;
      cbn [andb negb]; [ | exact I ].
    destruct (arity_eqb rta (code_result_arity cc)) eqn:Hra2;
      cbn [andb negb]; [ | exact I ].
    assert (Hk' : kinds_eqb (map kind_of_value vs')
                    (unarize (ci_params_arity ci)) = true).
    { apply kinds_eqb_eq. apply kinds_eqb_eq in Hk.
      rewrite (CSP.vrel_shape_kinds _ _ _ Hv Hnd), Hk. exact Hsh. }
    assert (Hkp' : kinds_per_parameter_eqb
                     (unarize_per_parameter (ci_params_arity ci))
                     (unarize_per_parameter (ci_params_arity ci)) = true)
      by (apply kinds_per_parameter_eqb_eq; reflexivity).
    rewrite Hk', Hkp'. cbn [andb negb].
    destruct (values_of_subkinds S vs (code_params_subkinds cc)) eqn:Hsk;
      cbn [negb]; [ | exact I ].
    rewrite (CSP.sks_follow2_statics _ _ _ S S' vs vs' Hsks Hsv Hv Hsk).
    cbn [negb].
    rewrite Hpk in Hnc, Hpcv |- *.
    destruct (bind_params (map fst pk) vs [(code_my_closure cc, c1)])
      as [hv | ] eqn:Hb; [ | exact I ].
    destruct (bind_vrel_c sh vs vs' pk pk'
                [(code_my_closure cc, c1)] [(code_my_closure cc, c2)] hv
                (CSP.vrel_fits _ _ _ Hv _ Hfits) Hrel2
                (my_closure_env ci (code_my_closure cc) c1 c2 Hmcok Hcl)
                Hnc Hb)
      as (hv' & Hb' & Hrel).
    exists hv, hv'. split; [ reflexivity | split ].
    2: { split; [ exact Hrel | ].
         exact (car_rel_code_env CV _ vs _ c1 hv hv' Hpcv Hmcv Hb). }
    rewrite Hpk', Hmc, Hb', Hret, Hexn. reflexivity.

Qed.

(* The same, of code none of whose parameters is unboxed, with the same
   arguments in both runs. *)
Lemma call_code_entered (id : code_id) (ci : code_info) (cc cc' : code)
    (c1 c2 : value) (vs : list value) (aa rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rcd : read_record) :
  code_frame M CH CS id cc cc' ci ->
  code_carriers_ok CV KS cc ->
  rv M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK) (code_body cc)
    (code_body cc') ->
  class_rel (ci_my_closure ci) c1 c2 -> static_values S' = static_values S ->
  plain_shapes (ci_params ci) = true ->
  match call_code c1 cc vs aa rta r x S empty_heap rcd with
  | Undefined => True
  | Exit _ _ _ _ => False
  | Step s1 =>
    ∃ hv hv' : env,
      s1 = State (code_body cc) hv
             [(code_return_continuation cc, r);
              (code_exn_continuation cc, x)]
             S empty_heap rcd
      ∧ call_code c2 cc' vs aa rta r' x' S' empty_heap rcd
        = Step (State (code_body cc') hv'
                  [(code_return_continuation cc, r');
                   (code_exn_continuation cc, x')]
                  S' empty_heap rcd)
      ∧ env_rel_f M CH CV hv hv'
  end.
Proof.
  intros Hframe Hco Hcbody Hcl Hsv Hp.
  pose proof (call_code_entered_u id ci cc cc' c1 c2 vs vs aa aa rta r r' x x'
                S S' rcd Hframe Hco Hcbody Hcl Hsv) as H.

  rewrite Hp in H. exact (H (conj eq_refl eq_refl)).
Qed.

(* A direct call [ap] of the code [id] in the first run, and [ap2] in the
   second, of the same callee, the arguments those of [ap] at the shapes
   of the parameters of the code ([args_frame]): both runs enter related
   code, the frames of their return continuations unrelated. *)
Lemma call_entered_u (ap ap2 : apply_expr) (id : code_id) (ci : code_info)
    (vars vars' : env) (conts conts' : cont_env) (S S' : static_env)
    (rcd : read_record) :
  ap_call_kind ap = Direct id -> CS id = Some ci ->
  callee_ok M CH ci (ap_callee ap) ->
  forallb (plain_simple M) (exn_extra_simples ap) = true ->
  length (ap_args_arity ap) = ci_nparams ci ->
  ap_callee ap2 = ap_callee ap -> ap_call_kind ap2 = ap_call_kind ap ->
  ap_exn_continuation ap2 = ap_exn_continuation ap ->
  ap_exn_extra_args ap2 = ap_exn_extra_args ap ->
  ap_return_arity ap2 = ap_return_arity ap ->
  args_frame M ci ap (ap_args ap2) (ap_args_arity ap2) ->
  env_rel_c M CH vars vars' -> statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  match step (State (Apply ap) vars conts S empty_heap rcd) with
  | Undefined => True
  | Exit _ _ _ _ => False
  | Step s1 =>
    ∃ (cc cc' : code) (hv hv' : env) (extra : list value),
      s1 = State (code_body cc) hv
             [(code_return_continuation cc,
               resolve (ap_continuation ap) conts);
              (code_exn_continuation cc,
               with_extra_args (resolve (ap_exn_continuation ap) conts)
                 extra)]
             S empty_heap rcd
      ∧ step (State (Apply ap2) vars' conts' S' empty_heap rcd)
        = Step (State (code_body cc') hv'
                  [(code_return_continuation cc,
                    resolve (ap_continuation ap2) conts');
                   (code_exn_continuation cc,
                    with_extra_args (resolve (ap_exn_continuation ap) conts')
                      extra)]
                  S' empty_heap rcd)
      ∧ env_rel_f M CH CV hv hv'
      ∧ code_carriers_ok CV KS cc
      ∧ rv M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK) (code_body cc)
          (code_body cc')
  end.
Proof.
  intros Hkind Hci Hcallee Hextra Hlen Hc2e Hk2e Hexn2 Hex2 Hrta2 Hargs Hvars
    Hst.
  rewrite step_apply.
  destruct (eval_simple vars (ap_callee ap)) as [c1 | ] eqn:Hc1;
    [ | exact I ].
  destruct (eval_simples vars (ap_args ap)) as [vs | ] eqn:Hvs;
    [ | exact I ].
  destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ] eqn:Hex;
    [ | exact I ].
  destruct (callee_eval ci (ap_callee ap) vars vars' c1 Hvars Hcallee Hc1)
    as (c2 & Hc2 & Hcl).
  unfold call_function, run_call, shape_of_call. rewrite Hkind.
  cbn beta iota. unfold shape_of_closure_call.
  destruct (closure_of S c1) as [[called sl1] | ] eqn:Hcl1; [ | exact I ].
  destruct (closure_of_class _ S S' c1 c2 called sl1 Hcl (proj1 Hst) Hcl1)
    as (sl2 & Hcl2).
  destruct (Pos.eqb called id) eqn:Hid; [ | exact I ].
  apply Pos.eqb_eq in Hid. subst called.
  destruct (lookup id (static_code S)) as [cc | ] eqn:Hcc; [ | exact I ].
  destruct (proj2 (proj2 Hst) id cc Hcc)
    as (cc' & Hcc' & ci' & Hframe & Hco & Hcbody).
  pose proof Hframe as (Hci' & Hpf & _ & _ & _ & _ & Htup & Htup' & Hlenc
                        & _).
  rewrite Hci in Hci'. injection Hci' as <-.
  assert (Hvs' : ∃ vs' : list value,
             eval_simples vars' (ap_args ap2) = Some vs'
             ∧ length (ap_args_arity ap2) = length (code_params_arity cc')
             ∧ if plain_shapes (ci_params ci) then
                 vs' = vs ∧ ap_args_arity ap2 = ap_args_arity ap
               else
                 CSP.vrel (ci_params ci) vs vs'
                 ∧ ap_args_arity ap2 = ci_params_arity ci
                 ∧ CSP.shape_kinds (ci_params ci) (unarize (ap_args_arity ap))
                   = unarize (ci_params_arity ci)).
  { unfold args_frame in Hargs. unfold params_frame in Hpf.
    destruct (plain_shapes (ci_params ci)).
    - destruct Hargs as (-> & -> & Hpl). destruct Hpf as (_ & Hpa & _).
      exists vs.
      split; [ rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hpl);
               exact Hvs | ].
      split; [ rewrite Hpa, Hlen, Hlenc; reflexivity | ].
      split; reflexivity.
    - destruct Hargs as (Hrel2 & Haa & Hsh).
      destruct Hpf as (_ & _ & _ & Hpa & Hlpa & _).
      destruct (CSP.args_vrel M [] _ _ _ Hrel2 vars vars' vs
                  (env_rel_2 _ _ (proj1 Hvars)) Hvs)
        as (vs' & Hvs' & Hv).
      exists vs'. split; [ exact Hvs' | ].
      split; [ rewrite Haa, Hpa; reflexivity | ].
      split; [ exact Hv | split; [ exact Haa | exact Hsh ] ]. }
  destruct Hvs' as (vs' & Hvs' & Hlen2 & Hshape).
  unfold arguments_for_code. rewrite Htup. cbn beta iota.
  unfold shape_of_code_call. rewrite Hlen, <- Hlenc, Nat.eqb_refl.
  cbn beta iota.
  pose proof (call_code_entered_u id ci cc cc' c1 c2 vs vs' (ap_args_arity ap)
                (ap_args_arity ap2) (ap_return_arity ap)
                (resolve (ap_continuation ap) conts)
                (resolve (ap_continuation ap2) conts')
                (with_extra_args (resolve (ap_exn_continuation ap) conts)
                   extra)
                (with_extra_args (resolve (ap_exn_continuation ap) conts')
                   extra)
                S S' rcd Hframe Hco Hcbody Hcl (proj1 Hst) Hshape)
    as Hentered.
  destruct (call_code c1 cc vs (ap_args_arity ap) (ap_return_arity ap)
              (resolve (ap_continuation ap) conts)
              (with_extra_args (resolve (ap_exn_continuation ap) conts)
                 extra)
              S empty_heap rcd)
    as [s1 | | ]; [ | contradiction | exact I ].
  destruct Hentered as (hv & hv' & -> & Hcall' & Hrel).
  exists cc, cc', hv, hv', extra. split; [ reflexivity | ].
  split; [ | split; [ exact Hrel | split; [ exact Hco | exact Hcbody ] ] ].
  rewrite step_apply, Hc2e, Hk2e, Hexn2, Hrta2, Hc2, Hvs'.
  change (exn_extra_simples ap2) with (map fst (ap_exn_extra_args ap2)).
  rewrite Hex2.
  change (map fst (ap_exn_extra_args ap)) with (exn_extra_simples ap).
  rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hextra), Hex.
  unfold call_function, run_call, shape_of_call. rewrite Hkind.
  cbn beta iota. unfold shape_of_closure_call.
  rewrite Hcl2, Pos.eqb_refl, Hcc'.
  unfold arguments_for_code. rewrite Htup'. cbn beta iota.
  unfold shape_of_code_call. rewrite Hlen2, Nat.eqb_refl.
  cbn beta iota. exact Hcall'.
Qed.

(* A call of [call_ok_c], the second run returning to [k2]: both runs
   enter related code, the frames of their return continuations
   unrelated. *)
Lemma call_entered (ap : apply_expr) (k2 : continuation) (id : code_id)
    (ci : code_info) (vars vars' : env) (conts conts' : cont_env)
    (S S' : static_env) (rcd : read_record) :
  call_ok_c M CH CS ap id ci ->
  env_rel_c M CH vars vars' -> statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  match step (State (Apply ap) vars conts S empty_heap rcd) with
  | Undefined => True
  | Exit _ _ _ _ => False
  | Step s1 =>
    ∃ (cc cc' : code) (hv hv' : env) (extra : list value),
      s1 = State (code_body cc) hv
             [(code_return_continuation cc,
               resolve (ap_continuation ap) conts);
              (code_exn_continuation cc,
               with_extra_args (resolve (ap_exn_continuation ap) conts)
                 extra)]
             S empty_heap rcd
      ∧ step (State (Apply (with_continuation ap k2)) vars' conts' S'
                empty_heap rcd)
        = Step (State (code_body cc') hv'
                  [(code_return_continuation cc, resolve k2 conts');
                   (code_exn_continuation cc,
                    with_extra_args (resolve (ap_exn_continuation ap) conts')
                      extra)]
                  S' empty_heap rcd)
      ∧ env_rel_f M CH CV hv hv'
      ∧ code_carriers_ok CV KS cc
      ∧ rv M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK) (code_body cc)
          (code_body cc')
  end.
Proof.
  intros (Hkind & Hci & Hcallee & Hargs & Hextra & Hlen & Hpl) Hvars Hst.
  refine (call_entered_u ap (with_continuation ap k2) id ci vars vars' conts
            conts' S S' rcd Hkind Hci Hcallee Hextra Hlen eq_refl eq_refl
            eq_refl eq_refl eq_refl _ Hvars Hst).
  unfold args_frame. rewrite Hpl.
  split; [ reflexivity | split; [ reflexivity | exact Hargs ] ].
Qed.

(* The frames of code entered: those of its exception continuation
   related, and those of its return continuation if it may return. *)
Lemma no_carriers_nil : no_carriers [].
Proof. intros n. destruct n; reflexivity. Qed.

(* Frames given values none of which is a carrier, at any shapes of
   that kind. *)
Lemma cont_rel_v_nos (os os' : list (option (list (option closure_repr))))
    (c c' : cont_value) :
  no_carriers os -> no_carriers os' ->
  cont_rel_v M CH CS RCH W REM CV KS DK os c c' ->
  cont_rel_v M CH CS RCH W REM CV KS DK os' c c'.
Proof.
  intros Hos Hos' H. destruct H.
  - eapply cont_rel_v_closure; try eassumption.
    intros n p Hp. rewrite (Hos' n).
    match goal with
    | H : params_fit _ _ _ ps |- _ => specialize (H n p Hp)
    end.
    rewrite (Hos n) in *. assumption.
  - apply cont_rel_v_outer. exact Hos'.
  - apply cont_rel_v_extra; assumption.
  - apply cont_rel_v_wrap; assumption.
  - apply cont_rel_v_over; assumption.
Qed.

Lemma resolve_rel0 (D : list continuation) (conts conts' : cont_env)
    (k : continuation) :
  conts_rel_v M CH CS RCH W REM CV KS DK D conts conts' -> k ∉ D ->
  no_carriers (KS k) ->
  cont_rel_v M CH CS RCH W REM CV KS DK [] (resolve k conts)
    (resolve k conts').
Proof.
  intros H Hk Hn. apply (cont_rel_v_nos (KS k) [] _ _ Hn no_carriers_nil).
  exact (H k Hk).
Qed.

Lemma code_conts_rel (ci : code_info) (cc : code) (r r' x x' : cont_value) :
  code_carriers_ok CV KS cc ->
  (ci_never ci = false -> cont_rel_v M CH CS RCH W REM CV KS DK [] r r') ->
  cont_rel_v M CH CS RCH W REM CV KS DK [] x x' ->
  conts_rel_v M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK)
    [(code_return_continuation cc, r); (code_exn_continuation cc, x)]
    [(code_return_continuation cc, r'); (code_exn_continuation cc, x')].
Proof.
  intros (Hnr & Hne & _ & _) Hr Hx k Hk. unfold resolve. rewrite !lookup_cons.
  destruct (Pos.eqb k (code_return_continuation cc)) eqn:E.
  - apply Pos.eqb_eq in E. subst k.
    apply (cont_rel_v_nos [] _ _ _ no_carriers_nil Hnr). apply Hr.
    unfold code_dead in Hk. destruct (ci_never ci); [ | reflexivity ].
    exfalso. apply Hk. apply in_or_app. left. left. reflexivity.
  - destruct (Pos.eqb k (code_exn_continuation cc)) eqn:E2.
    + apply Pos.eqb_eq in E2. subst k.
      exact (cont_rel_v_nos [] _ _ _ no_carriers_nil Hne Hx).
    + constructor. apply DK_KS. intros Hin. apply Hk. apply in_or_app.
      right. exact Hin.
Qed.

(* The exception continuation of a call with extra arguments. *)
Lemma cont_rel_with_extra (c c' : cont_value) (extra : list value) :
  cont_rel_v M CH CS RCH W REM CV KS DK [] c c' ->
  cont_rel_v M CH CS RCH W REM CV KS DK [] (with_extra_args c extra)
    (with_extra_args c' extra).
Proof.
  intros H. destruct extra; [ exact H | ].
  exact (cont_rel_v_extra M CH CS RCH W REM CV KS DK [] _ _ _ no_carriers_nil
           H).

Qed.

(* The first run at a call of a variable [f]: a partial application that
   [f] holds is made by the machine, with fewer groups of arguments than
   its code has parameters, and the code of the closure that [f] holds, or
   of the closure that a call of it calls, is in [RCH] of [f]. *)
Local Abbreviation flow_ok :=
  (FlambdaReaperUnboxingRefinesClosuresSimProofs.flow_ok RCH).

(* The closure of a partial application that the machine made, called
   with one group of arguments more, is not over-applied
   (FlambdaReaperUnboxingRefinesCallsSimProofs.partial_one_no_over, of the
   bound of the partial application alone). *)
Lemma partial_one_no_over_b (S : static_env) (cl : value)
    (applied : list value) (aa : arity) (vs : list value)
    (g : arity_component) (rta : arity) (cl0 : value) (c0 : code)
    (ws rest : list value) (aa0 ra1 : arity) :
  PGP.pa_bound S cl aa ->
  (∀ (id : code_id) (c : code),
     lookup id (static_code S) = Some c -> code_is_tupled c = false) ->
  shape_of_closure_call S cl Indirect_unknown_arity (applied ++ vs)
    (aa ++ [g]) rta
  <> Some (Over_call cl0 c0 ws rest aa0 ra1).
Proof.
  intros Hb Hcodes H.
  destruct Hb as (called' & slots' & c' & Hcl' & Hc' & Hlt').
  destruct (shape_of_closure_call_cases _ _ _ _ _ _ _ H)
    as (called & slots & c & vs' & aa' & Hcl & Hc & _ & Hargs & Hcall).
  rewrite Hcl' in Hcl. injection Hcl as <- <-.
  rewrite Hc' in Hc. injection Hc as <-.
  pose proof (Hcodes called' c' Hc') as Htup.
  unfold arguments_for_code in Hargs. rewrite Htup in Hargs.
  injection Hargs as <- <-.
  destruct (shape_of_code_call_cases _ _ _ _ _ _ Hcall)
    as [[_ E] | [(Hlt & _ & _ & _) | (_ & _ & _ & _ & E)]];
    try discriminate E.
  rewrite length_app in Hlt. cbn [length] in Hlt. lia.
Qed.

(* The same closure called in both runs: the call is of the same shape,
   of related code. *)
Lemma closure_shape_rel (S S' : static_env) (cl : value) (kind : call_kind)
    (vs : list value) (ra rta : arity) :
  (∀ (id : code_id) (sl : list (value_slot * value)) (ci : code_info),
     closure_of S cl = Some (id, sl) -> CS id = Some ci ->
     plain_shapes (ci_params ci) = true) ->
  statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  match shape_of_closure_call S cl kind vs ra rta with
  | Some (Full_call cl0 c vs0 aa) =>
    ∃ (called : code_id) (sl : list (value_slot * value)) (c' : code)
      (ci : code_info),
      closure_of S cl = Some (called, sl) ∧ cl0 = cl
      ∧ code_frame M CH CS called c c' ci ∧ code_carriers_ok CV KS c
      ∧ rv M CH CS RCH W REM CV KS DK (code_dead ci c ++ DK) (code_body c)
          (code_body c')
      ∧ shape_of_closure_call S' cl kind vs ra rta
        = Some (Full_call cl c' vs0 aa)
  | Some (Partial_call p) =>
    shape_of_closure_call S' cl kind vs ra rta = Some (Partial_call p)
  | Some (Over_call cl0 c ws rest aa ra1) =>
    ∃ (called : code_id) (sl : list (value_slot * value)) (c' : code)
      (ci : code_info),
      closure_of S cl = Some (called, sl) ∧ cl0 = cl
      ∧ code_frame M CH CS called c c' ci ∧ code_carriers_ok CV KS c
      ∧ rv M CH CS RCH W REM CV KS DK (code_dead ci c ++ DK) (code_body c)
          (code_body c')
      ∧ shape_of_closure_call S' cl kind vs ra rta
        = Some (Over_call cl c' ws rest aa ra1)
  | None => True
  end.
Proof.
  intros Hpl Hst. unfold shape_of_closure_call. cbv zeta.
  rewrite (closure_of_values S S' cl (proj1 Hst)).
  destruct (closure_of S cl) as [[called sl] | ] eqn:Hcl; [ | exact I ].
  destruct (lookup called (static_code S)) as [c | ] eqn:Hc.
  2: { destruct (match kind with
                 | Direct named => Pos.eqb called named
                 | Indirect_unknown_arity => true
                 | Indirect_known_arity code_ids =>
                   (code_ids_allow code_ids called
                    && known_arity_full S called ra)%bool
                 end); exact I. }
  destruct (proj2 (proj2 Hst) called c Hc)
    as (c' & Hc' & ci & Hframe & Hco & Hbody).
  pose proof Hframe as (_ & Hpf & _ & _ & _ & Hra & Htup & Htup' & _).
  pose proof (proj1 (proj2 (params_frame_plain ci c c'
                              (Hpl called sl ci eq_refl (proj1 Hframe)) Hpf)))
    as Hpa.
  assert (Hka : known_arity_full S' called ra = known_arity_full S called ra)
    by (unfold known_arity_full; rewrite Hc, Hc', Htup, Htup', Hpa;
        reflexivity).
  rewrite Hka, Hc'.
  destruct (match kind with
            | Direct named => Pos.eqb called named
            | Indirect_unknown_arity => true
            | Indirect_known_arity code_ids =>
              (code_ids_allow code_ids called
               && known_arity_full S called ra)%bool
            end); [ | exact I ].
  unfold arguments_for_code. rewrite Htup, Htup'. cbn beta iota.
  unfold shape_of_code_call. rewrite Hpa, Hra, Htup'. cbv zeta.
  destruct (Nat.eqb (length ra) (length (code_params_arity c))).
  - exists called, sl, c', ci.
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact Hframe | split; [ exact Hco | ] ].
    split; [ exact Hbody | reflexivity ].
  - destruct (kinds_eqb (map kind_of_value vs) (unarize ra)
              && partial_or_over_application ra rta (code_params_arity c)
                   (code_result_arity c))%bool;
      [ | exact I ].
    destruct (Nat.ltb (length (code_params_arity c)) (length ra)).
    + exists called, sl, c', ci.
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ exact Hframe | split; [ exact Hco | ] ].
    split; [ exact Hbody | reflexivity ].
    + rewrite Htup. reflexivity.
Qed.

(* A call of a closure in both runs, of code whose [my_closure] is plain:
   both runs enter related code with the frames given, through what is
   left of an over-application if the call over-applies (of code of [REM]
   whose [my_closure] is plain), or give the same partial application to
   their frames, which answer it. *)
Lemma closure_call_answered (cl : value) (kind : call_kind)
    (vs : list value) (ra rta : arity) (r r' x x' : cont_value)
    (S S' : static_env) (rcd : read_record) :
  (∀ (id : code_id) (sl : list (value_slot * value)) (ci : code_info),
     closure_of S cl = Some (id, sl) -> CS id = Some ci -> ci_plain ci) ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity),
     shape_of_closure_call S cl kind vs ra rta
     = Some (Over_call cl0 c0 ws rest aa ra1) ->
     ∀ (id : code_id) (ci : code_info),
       REM id -> CS id = Some ci -> ci_plain ci) ->
  cont_rel_v M CH CS RCH W REM CV KS DK [] r r' ->
  cont_rel_v M CH CS RCH W REM CV KS DK [] x x' ->
  statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  (∀ p : value,
     shape_of_closure_call S cl kind vs ra rta = Some (Partial_call p) ->
     match apply_cont_value r [p] S empty_heap rcd with
     | Undefined => True
     | Exit k ws hp rd1 =>
       apply_cont_value r' [p] S' empty_heap rcd = Exit k ws hp rd1
     | Step s1 =>
       ∃ t1 : state,
         apply_cont_value r' [p] S' empty_heap rcd = Step t1
         ∧ related_v M CH CS RCH W REM CV KS DK s1 t1
     end) ->
  match
    run_call (fun p => apply_cont_value r [p] S empty_heap rcd)
      (shape_of_closure_call S cl kind vs ra rta) rta r x S empty_heap rcd
  with
  | Undefined => True
  | Exit k ws hp rd1 =>
    run_call (fun p => apply_cont_value r' [p] S' empty_heap rcd)
      (shape_of_closure_call S' cl kind vs ra rta) rta r' x' S' empty_heap
      rcd
    = Exit k ws hp rd1
  | Step s1 =>
    ∃ t1 : state,
      run_call (fun p => apply_cont_value r' [p] S' empty_heap rcd)
        (shape_of_closure_call S' cl kind vs ra rta) rta r' x' S'
        empty_heap rcd
      = Step t1
      ∧ related_v M CH CS RCH W REM CV KS DK s1 t1
  end.
Proof.
  intros Hmy Hover Hr Hx Hst Hpart.
  pose proof (closure_shape_rel S S' cl kind vs ra rta
                (fun id sl ci H1 H2 => proj2 (Hmy id sl ci H1 H2)) Hst)
    as Hsh.
  destruct (shape_of_closure_call S cl kind vs ra rta)
    as [[cl0 c vs0 aa | cl0 c ws rest aa ra1 | p] | ] eqn:E;
    [ | | | exact I ].
  - destruct Hsh
    as (called & sl & c' & ci & Hcl & -> & Hframe & Hco & Hbody & Hsh).
    rewrite Hsh. cbn [run_call].
    assert (Hclass : class_rel (ci_my_closure ci) cl cl)
      by (rewrite (proj1 (Hmy called sl ci Hcl (proj1 Hframe))); reflexivity).
    pose proof (call_code_entered called ci c c' cl cl vs0 aa rta r r' x x'
                  S S' rcd Hframe Hco Hbody Hclass (proj1 Hst)
                  (proj2 (Hmy called sl ci Hcl (proj1 Hframe))))
      as Hentered.
    destruct (call_code cl c vs0 aa rta r x S empty_heap rcd) as [s1 | | ];
      [ | contradiction | exact I ].
    destruct Hentered as (hv & hv' & -> & Hcall & Hrel).
    eexists. split; [ exact Hcall | ].
    left. exists (code_dead ci c ++ DK).
    split; [ exact Hbody | split; [ exact Hrel | ] ].
    split; [ | split; [ exact Hst | repeat split ] ].
    apply code_conts_rel; [ exact Hco | intros _; exact Hr | exact Hx ].
  - destruct Hsh
    as (called & sl & c' & ci & Hcl & -> & Hframe & Hco & Hbody & Hsh).
    rewrite Hsh. cbn [run_call].
    pose proof Hframe as (_ & _ & _ & _ & _ & Hra & _).
    rewrite Hra.
    assert (Hclass : class_rel (ci_my_closure ci) cl cl)
      by (rewrite (proj1 (Hmy called sl ci Hcl (proj1 Hframe))); reflexivity).
    pose proof (call_code_entered called ci c c' cl cl ws aa
                  (code_result_arity c) (Over_application rest ra1 rta r x)
                  (Over_application rest ra1 rta r' x') x x' S S' rcd Hframe
                  Hco Hbody Hclass (proj1 Hst)
                  (proj2 (Hmy called sl ci Hcl (proj1 Hframe))))
      as Hentered.
    destruct (call_code cl c ws aa (code_result_arity c)
                (Over_application rest ra1 rta r x) x S empty_heap rcd)
      as [s1 | | ]; [ | contradiction | exact I ].
    destruct Hentered as (hv & hv' & -> & Hcall & Hrel).
    eexists. split; [ exact Hcall | ].
    left. exists (code_dead ci c ++ DK).
    split; [ exact Hbody | split; [ exact Hrel | ] ].
    split; [ | split; [ exact Hst | repeat split ] ].
    apply code_conts_rel; [ exact Hco | intros _ | exact Hx ].
    apply cont_rel_v_over; [ exact no_carriers_nil | exact Hr | exact Hx | ].
    exact (Hover _ _ _ _ _ _ eq_refl).
  - rewrite Hsh. cbn [run_call]. exact (Hpart p eq_refl).
Qed.

(* A continuation applied in both runs to the same values, what is left
   of an over-application calling code of [REM] ([PGP.cont_rem_ok]). *)
Lemma values_fit_nil (vs : list value) : values_fit [] vs vs.
Proof.
  split; [ reflexivity | ]. intros n v v' Hv Hv'. rewrite Hv in Hv'.
  injection Hv' as <-. destruct n; reflexivity.
Qed.

Lemma cont_answered (os : list (option (list (option closure_repr))))
    (c c' : cont_value) (vs vs' : list value)
    (S S' : static_env) (rd : read_record) :
  cont_rel_v M CH CS RCH W REM CV KS DK os c c' -> values_fit os vs vs' ->
  statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  PGP.cont_rem_ok REM S c vs ->
  match apply_cont_value c vs S empty_heap rd with
  | Undefined => True
  | Exit k ws hp rd1 =>
    apply_cont_value c' vs' S' empty_heap rd = Exit k ws hp rd1
  | Step s1 =>
    ∃ t1 : state,
      apply_cont_value c' vs' S' empty_heap rd = Step t1
      ∧ related_v M CH CS RCH W REM CV KS DK s1 t1
  end.
Proof.
  intros Hc Hfit Hst. revert vs vs' Hfit.
  induction Hc as [os D ps md h h' vars vars' conts conts' rec rec' Hps Hh
                     Hvars Hconts _ Hrec | os k Hos | os c c' extra Hos Hc IH
                  | os cps cmd k cargs cvars cconts wps wmd wargs wvars wconts
                      Hos Hk _ Hvars HW Hwrap
                  | os remaining ra rta c c' e e' Hos Hc IHc He _ Hremp];
    intros vs vs' Hfit Hrem; cbn [apply_cont_value];
    [ | rewrite (shapes_none_same os vs vs' Hos Hfit); reflexivity
      | rewrite (shapes_none_same os vs vs' Hos Hfit);
        exact (IH _ _ (values_fit_nil _) Hrem)
      | rewrite (shapes_none_same os vs vs' Hos Hfit)
      | rewrite (shapes_none_same os vs vs' Hos Hfit) ].
  3: { (* What is left of an over-application: both runs call the value
          they are given, of code of [REM], with the arguments left. *)
    destruct vs as [ | v [ | v' vs]]; cbn beta iota; [ exact I | | exact I ].
    cbn [PGP.cont_rem_ok] in Hrem. destruct Hrem as [Hcode Hshape].
    unfold shape_of_call in Hshape |- *.
    destruct (partial_application_of v) as [[[cl applied] aa] | ] eqn:Hpv.
    - destruct ra as [ | g ra']; [ exact I | ].
      destruct (kinds_eqb (map kind_of_value remaining) (unarize (g :: ra')));
        [ | exact I ].
      apply closure_call_answered; try assumption.
      + intros id sl ci Hcl Hci. apply (Hremp id ci); [ | exact Hci ].
        apply (Hcode id sl). unfold PGP.closure_called. rewrite Hpv.
        exact Hcl.
      + intros _ _ _ _ _ _ _. exact Hremp.
      + intros p Hp. rewrite Hp in Hshape. exact (IHc [p] [p] (values_fit_nil _)
                                                  Hshape).
    - apply closure_call_answered; try assumption.
      + intros id sl ci Hcl Hci. apply (Hremp id ci); [ | exact Hci ].
        apply (Hcode id sl). unfold PGP.closure_called. rewrite Hpv.
        exact Hcl.
      + intros _ _ _ _ _ _ _. exact Hremp.
      + intros p Hp. rewrite Hp in Hshape. exact (IHc [p] [p] (values_fit_nil _)
                                                  Hshape). }
  2: { (* The wrappers: both runs come within them. *)
    destruct Hwrap as (Hkinds & Hsk & Hbind). rewrite Hkinds.
    destruct (kinds_eqb (map kind_of_value vs) (hm_params_kinds cmd))
      eqn:Hke; [ | exact I ].
    destruct (values_of_subkinds S vs (hm_params_subkinds cmd)) eqn:Hs;
      [ | exact I ].
    rewrite (values_of_subkinds_same_values S' S vs _ (proj1 Hst)),
      (Hsk S vs Hke Hs).
    destruct (bind_params cps vs cvars) as [hv | ] eqn:Hb; [ | exact I ].
    destruct (Hbind vs cvars wvars hv Hb) as (hv' & Hb' & Hargs).
    rewrite Hb'. eexists. split; [ reflexivity | ].
    right. right.
    exists {| ac_continuation := k; ac_args := cargs;
              ac_trap_action := None |},
      {| ac_continuation := k; ac_args := wargs; ac_trap_action := None |}.
    cbn [state_expr state_vars state_conts state_statics state_heap
         state_reads rec_closures map app ac_continuation ac_args].
    split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ] ].
    split; [ exact Hk | split; [ exact Hargs | ] ].
    split; [ exact (env_rel_cw_bind cps wps vs cvars wvars hv hv' (proj1 Hvars)
                      HW Hb Hb') | ].
    split; [ exact Hst | repeat split ]. }
  rewrite (shapes_kinds os vs vs' Hfit).
  destruct (kinds_eqb (map kind_of_value vs) (hm_params_kinds md));
    [ | exact I ].
  destruct (values_of_subkinds S vs (hm_params_subkinds md)) eqn:Hsk;
    [ | exact I ].
  rewrite (shapes_subkinds S S' os vs vs' _ (proj1 Hst) Hfit Hsk).
  destruct (bind_params ps vs vars) as [hv | ] eqn:Hb; [ | exact I ].
  destruct (bind_params_shapes ps os vs vs' vars vars' hv Hps Hfit Hvars Hb)
    as (hv' & Hb' & Hrel).
  rewrite Hb'. eexists. split; [ reflexivity | ].
  left. exists (without (map fst rec) D).
  split; [ exact Hh | split; [ exact Hrel | ] ].
  split; [ exact (rec_closures_rel D rec rec' vars vars' conts conts' Hrec
                    Hvars Hconts) | ].
  split; [ exact Hst | repeat split ].
Qed.

(* The call of the same closure in both runs, of code whose [my_closure]
   is plain, which is not an over-application: both runs enter related
   code, or give the same partial application to related frames. *)
Lemma ind_closure_answered (b : bool) (f : variable) (cl : value)
    (kind : call_kind) (vs : list value) (ra rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rcd : read_record) :
  (∀ (id : code_id) (sl : list (value_slot * value)),
     closure_of S cl = Some (id, sl) -> RCH b f id) ->
  (∀ (id : code_id) (ci : code_info),
     RCH b f id -> CS id = Some ci -> ci_plain ci) ->
  (∀ (cl0 : value) (c0 : code) (ws rest : list value) (aa ra1 : arity),
     shape_of_closure_call S cl kind vs ra rta
     <> Some (Over_call cl0 c0 ws rest aa ra1)) ->
  cont_rel_v M CH CS RCH W REM CV KS DK [] r r' ->
  cont_rel_v M CH CS RCH W REM CV KS DK [] x x' ->
  statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  PGP.shape_over_ok (fun _ => True) S (PGP.cont_rem_ok REM S r)
    (shape_of_closure_call S cl kind vs ra rta) ->
  match
    run_call (fun p => apply_cont_value r [p] S empty_heap rcd)
      (shape_of_closure_call S cl kind vs ra rta) rta r x S empty_heap rcd
  with
  | Undefined => True
  | Exit k ws hp rd1 =>
    run_call (fun p => apply_cont_value r' [p] S' empty_heap rcd)
      (shape_of_closure_call S' cl kind vs ra rta) rta r' x' S' empty_heap
      rcd
    = Exit k ws hp rd1
  | Step s1 =>
    ∃ t1 : state,
      run_call (fun p => apply_cont_value r' [p] S' empty_heap rcd)
        (shape_of_closure_call S' cl kind vs ra rta) rta r' x' S'
        empty_heap rcd
      = Step t1
      ∧ related_v M CH CS RCH W REM CV KS DK s1 t1
  end.
Proof.
  intros Hrch Hmy Hno Hr Hx Hst Hsho.
  apply closure_call_answered; try assumption.
  - intros id sl ci Hcl Hci. exact (Hmy id ci (Hrch id sl Hcl) Hci).
  - intros cl0 c0 ws rest aa ra1 E. exfalso. exact (Hno _ _ _ _ _ _ E).
  - intros p E. rewrite E in Hsho.
    exact (cont_answered [] r r' [p] [p] S S' rcd Hr (values_fit_nil _) Hst
             Hsho).
Qed.


(* A call of [rv_call_ind]: the same in both runs. *)
Lemma ind_call_step (D : list continuation) (ap : apply_expr) (f : variable)
    (vars vars' : env) (conts conts' : cont_env) (S S' : static_env)
    (rcd : read_record) :
  ap_callee ap = Var f -> plain_variable M f = true ->
  ind_targets CS RCH ap f ->
  forallb (plain_simple M) (ap_args ap) = true ->
  forallb (plain_simple M) (exn_extra_simples ap) = true ->
  ap_continuation ap ∉ D -> ap_exn_continuation ap ∉ D ->
  no_carriers (KS (ap_continuation ap)) ->
  no_carriers (KS (ap_exn_continuation ap)) ->
  env_rel_c M CH vars vars' ->
  conts_rel_v M CH CS RCH W REM CV KS DK D conts conts' ->
  statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  flow_ok (State (Apply ap) vars conts S empty_heap rcd) ->
  PGP.step_rem_ok REM (State (Apply ap) vars conts S empty_heap rcd) ->
  match step (State (Apply ap) vars conts S empty_heap rcd) with
  | Undefined => True
  | Exit k ws hp rd1 =>
    step (State (Apply ap) vars' conts' S' empty_heap rcd)
    = Exit k ws hp rd1
  | Step s1 =>
    ∃ t1 : state,
      step (State (Apply ap) vars' conts' S' empty_heap rcd) = Step t1
      ∧ related_v M CH CS RCH W REM CV KS DK s1 t1
  end.
Proof.
  intros Hcallee Hf Hind Hargs Hextra Hk Hke Hnk Hnke Hvars Hconts Hst Hflow
    Hrem.
  assert (Hfv : eval_simple vars (Var f) = eval_simple vars' (Var f))
    by exact (plain_simple_eval M vars vars' (Var f) (proj1 Hvars) Hf).
  rewrite !step_apply, Hcallee, <- Hfv.
  rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hargs).
  rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hextra).
  cbn [eval_simple]. cbn [eval_simple] in Hfv.
  destruct (lookup f vars) as [v | ] eqn:Hv; [ | exact I ].
  destruct (eval_simples vars (ap_args ap)) as [vs | ] eqn:Hvs0;
    [ | exact I ].
  destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ];
    [ | exact I ].
  assert (Hsho : PGP.shape_over_ok (fun _ => True) S
                   (PGP.cont_rem_ok REM S
                      (resolve (ap_continuation ap) conts))
                   (shape_of_call S v (ap_call_kind ap) vs
                      (ap_args_arity ap) (ap_return_arity ap))).
  { unfold PGP.step_rem_ok in Hrem.
    cbn [state_expr state_vars state_statics state_conts] in Hrem.
    apply Hrem; [ rewrite Hcallee; exact Hv | exact Hvs0 ]. }
  destruct (Hflow ap f v eq_refl Hcallee Hv) as [Hpa Hrch].
  cbn [state_statics] in Hpa, Hrch.
  pose proof (resolve_rel0 D conts conts' _ Hconts Hk Hnk) as Hr.
  pose proof (cont_rel_with_extra _ _ extra
                (resolve_rel0 D conts conts' _ Hconts Hke Hnke))
    as Hx.
  assert (Htup : ∀ (id : code_id) (c : code),
            lookup id (static_code S) = Some c -> code_is_tupled c = false).
  { intros id c Hc.
    destruct (proj2 (proj2 Hst) id c Hc) as (c' & _ & ci & Hframe & _).
    exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 (proj2 Hframe))))))). }
  unfold call_function, ind_targets in *. revert Hsho.
  destruct (ap_call_kind ap) as [id | | ids] eqn:Hkind;
    [ contradiction | | ].
  - (* Of unknown arity, with one group of arguments. *)
    destruct Hind as [Hone Hmy].
    destruct (ap_args_arity ap) as [ | g [ | g' rest]] eqn:Haa;
      try discriminate Hone.
    assert (Hnp : ∀ (called : code_id) (sl : list (value_slot * value))
                    (c : code),
              closure_of S (call_closure v) = Some (called, sl) ->
              lookup called (static_code S) = Some c ->
              code_is_tupled c = false ∧ code_params_arity c <> []).
    { intros called sl c Hcl Hc.
      destruct (proj2 (proj2 Hst) called c Hc)
        as (c' & _ & ci & Hframe & _).
      pose proof Hframe as (Hci & _ & _ & _ & _ & _ & Htc & _ & Hlen
                            & _).
      split; [ exact Htc | ].
      destruct (Hmy called ci (proj2 (Hrch called sl) Hcl) Hci) as [_ Hne].
      intros He. rewrite He in Hlen. apply Hne. rewrite <- Hlen.
      reflexivity. }
    unfold shape_of_call.
    destruct (partial_application_of v) as [[[cl applied] aa0] | ] eqn:Hpv.
    + apply partial_application_of_some in Hpv. subst v.
      cbn beta iota.
      destruct (kinds_eqb (map kind_of_value vs) (unarize [g]));
        [ | intros _; exact I ].
      intros Hsho.
      apply (ind_closure_answered false f cl); try assumption.
      * intros id sl Hcl. exact (proj2 (Hrch id sl) Hcl).
      * intros id ci H1 H2. exact (proj1 (Hmy id ci H1 H2)).
      * intros cl0 c0 ws rest aa1 ra1.
        exact (partial_one_no_over_b S cl applied aa0 vs g
                 (ap_return_arity ap) cl0 c0 ws rest aa1 ra1
                 (Hpa cl applied aa0 eq_refl) Htup).
    + assert (Hcc : call_closure v = v)
        by (unfold call_closure; rewrite Hpv; reflexivity).
      rewrite Hcc in Hnp. intros Hsho.
      apply (ind_closure_answered false f v); try assumption.
      * intros id sl Hcl. apply (proj2 (Hrch id sl)). rewrite Hcc.
        exact Hcl.
      * intros id ci H1 H2. exact (proj1 (Hmy id ci H1 H2)).
      * intros cl0 c0 ws rest aa1 ra1.
        exact (CSP.closure_one_no_over S v Indirect_unknown_arity vs g
                 (ap_return_arity ap) cl0 c0 ws rest aa1 ra1 Hnp).
  - (* Of known arity. *)
    unfold shape_of_call. cbn beta iota. intros Hsho.
    apply (ind_closure_answered true f v); try assumption.
    + intros id sl Hcl. exact (proj1 (Hrch id sl) Hcl).
    + exact (CSP.known_arity_no_over S v ids vs (ap_args_arity ap)
               (ap_return_arity ap)).
Qed.
(* A call of [rv_call_over]: the same in both runs, which enter related
   code, through what is left of an over-application if it over-applies,
   or give the same partial application to related frames. *)
Lemma over_call_step (D : list continuation) (ap : apply_expr)
    (f : variable) (vars vars' : env) (conts conts' : cont_env)
    (S S' : static_env) (rcd : read_record) :
  ap_callee ap = Var f -> plain_variable M f = true ->
  ap_call_kind ap = Indirect_unknown_arity ->
  (∀ (id : code_id) (ci : code_info),
     RCH false f id ∨ REM id -> CS id = Some ci -> ci_plain ci)
  -> forallb (plain_simple M) (ap_args ap) = true ->
  forallb (plain_simple M) (exn_extra_simples ap) = true ->
  ap_continuation ap ∉ D -> ap_exn_continuation ap ∉ D ->
  no_carriers (KS (ap_continuation ap)) ->
  no_carriers (KS (ap_exn_continuation ap)) ->
  env_rel_c M CH vars vars' ->
  conts_rel_v M CH CS RCH W REM CV KS DK D conts conts' ->
  statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  flow_ok (State (Apply ap) vars conts S empty_heap rcd) ->
  PGP.step_rem_ok REM (State (Apply ap) vars conts S empty_heap rcd) ->
  match step (State (Apply ap) vars conts S empty_heap rcd) with
  | Undefined => True
  | Exit k ws hp rd1 =>
    step (State (Apply ap) vars' conts' S' empty_heap rcd)
    = Exit k ws hp rd1
  | Step s1 =>
    ∃ t1 : state,
      step (State (Apply ap) vars' conts' S' empty_heap rcd) = Step t1
      ∧ related_v M CH CS RCH W REM CV KS DK s1 t1
  end.
Proof.
  intros Hcallee Hf Hkind Hmy Hargs Hextra Hk Hke Hnk Hnke Hvars Hconts Hst
    Hflow
    Hrem.
  assert (Hfv : eval_simple vars (Var f) = eval_simple vars' (Var f))
    by exact (plain_simple_eval M vars vars' (Var f) (proj1 Hvars) Hf).
  rewrite !step_apply, Hcallee, <- Hfv.
  rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hargs).
  rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hextra).
  cbn [eval_simple]. cbn [eval_simple] in Hfv.
  destruct (lookup f vars) as [v | ] eqn:Hv; [ | exact I ].
  destruct (eval_simples vars (ap_args ap)) as [vs | ] eqn:Hvs0;
    [ | exact I ].
  destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ];
    [ | exact I ].
  assert (Hsho : PGP.shape_over_ok (fun _ => True) S
                   (PGP.cont_rem_ok REM S
                      (resolve (ap_continuation ap) conts))
                   (shape_of_call S v (ap_call_kind ap) vs
                      (ap_args_arity ap) (ap_return_arity ap))).
  { unfold PGP.step_rem_ok in Hrem.
    cbn [state_expr state_vars state_statics state_conts] in Hrem.
    apply Hrem; [ rewrite Hcallee; exact Hv | exact Hvs0 ]. }
  destruct (Hflow ap f v eq_refl Hcallee Hv) as [_ Hrch].
  cbn [state_statics] in Hrch.
  pose proof (resolve_rel0 D conts conts' _ Hconts Hk Hnk) as Hr.
  pose proof (cont_rel_with_extra _ _ extra
                (resolve_rel0 D conts conts' _ Hconts Hke Hnke))
    as Hx.
  unfold call_function. rewrite Hkind in Hsho |- *. revert Hsho.
  unfold shape_of_call.
  destruct (partial_application_of v) as [[[cl applied] aa] | ] eqn:Hpv.
  - destruct (ap_args_arity ap) as [ | g ra']; [ intros _; exact I | ].
    destruct (kinds_eqb (map kind_of_value vs) (unarize (g :: ra')));
      [ | intros _; exact I ].
    intros Hsho.
    apply closure_call_answered; try assumption.
    + intros id sl ci Hcl Hci. apply (Hmy id ci); [ left | exact Hci ].
      apply (proj2 (Hrch id sl)). unfold call_closure. rewrite Hpv.
      exact Hcl.
    + intros _ _ _ _ _ _ _ id ci H1 H2. exact (Hmy id ci (or_intror H1) H2).
    + intros p Hp. rewrite Hp in Hsho.
      exact (cont_answered [] _ _ [p] [p] S S' rcd Hr (values_fit_nil _)
               Hst Hsho).
  - intros Hsho.
    apply closure_call_answered; try assumption.
    + intros id sl ci Hcl Hci. apply (Hmy id ci); [ left | exact Hci ].
      apply (proj2 (Hrch id sl)). unfold call_closure. rewrite Hpv.
      exact Hcl.
    + intros _ _ _ _ _ _ _ id ci H1 H2. exact (Hmy id ci (or_intror H1) H2).
    + intros p Hp. rewrite Hp in Hsho.
      exact (cont_answered [] _ _ [p] [p] S S' rcd Hr (values_fit_nil _)
               Hst Hsho).
Qed.


(* A call of known arity is a full call. *)
Lemma known_arity_full_shape (S : static_env) (v : value)
    (ids : option (list code_id)) (vs : list value) (ra rta : arity)
    (sh : call_shape) :
  shape_of_closure_call S v (Indirect_known_arity ids) vs ra rta = Some sh ->
  ∃ (cl0 : value) (c : code) (vs0 : list value) (aa : arity),
    sh = Full_call cl0 c vs0 aa.
Proof.
  unfold shape_of_closure_call. cbv zeta.
  destruct (closure_of S v) as [[called slots] | ]; [ | discriminate ].
  unfold known_arity_full.
  destruct ra as [ | a ra']; [ rewrite andb_false_r; discriminate | ].
  destruct (lookup called (static_code S)) as [c | ] eqn:Hc;
    [ | rewrite andb_false_r; discriminate ].
  destruct (code_ids_allow ids called); [ | discriminate ].
  destruct (negb (code_is_tupled c)) eqn:Ht; [ | discriminate ].
  destruct (Nat.eqb (length (a :: ra')) (length (code_params_arity c)))
    eqn:Hl; [ | discriminate ].
  cbn [andb]. unfold arguments_for_code.
  apply negb_true_iff in Ht. rewrite Ht. cbn beta iota.
  unfold shape_of_code_call. rewrite Hl. intros H. injection H as <-.
  eexists _, _, _, _. reflexivity.
Qed.

(* A call of a closure of code that is not tupled, with as many groups of
   arguments as the code has parameters, is a full call. *)
Lemma closure_call_full (S : static_env) (cl : value) (kind : call_kind)
    (vs : list value) (ra rta : arity) (sh : call_shape) :
  shape_of_closure_call S cl kind vs ra rta = Some sh ->
  (∀ (called : code_id) (slots : list (value_slot * value)) (c : code),
     closure_of S cl = Some (called, slots) ->
     lookup called (static_code S) = Some c ->
     code_is_tupled c = false ∧ length ra = length (code_params_arity c)) ->
  ∃ (cl0 : value) (c : code) (vs0 : list value) (aa : arity),
    sh = Full_call cl0 c vs0 aa.
Proof.
  intros H Hcodes.
  destruct (shape_of_closure_call_cases _ _ _ _ _ _ _ H)
    as (called & slots & c & vs' & aa' & Hcl & Hc & _ & Hargs & Hcall).
  destruct (Hcodes called slots c Hcl Hc) as [Htup Hlen].
  unfold arguments_for_code in Hargs. rewrite Htup in Hargs.
  injection Hargs as <- <-.
  destruct (shape_of_code_call_cases _ _ _ _ _ _ Hcall)
    as [[_ ->] | [(Hlt & _) | (Hlt & _)]];
    [ eexists _, _, _, _; reflexivity | lia | lia ].
Qed.

(* The full call of the same closure in both runs, of code that never
   returns and whose [my_closure] is plain: both runs enter related
   code. *)
Lemma never_closure_entered (b : bool) (f : variable) (cl : value)
    (kind : call_kind) (vs : list value) (ra rta : arity)
    (r r' x x' : cont_value) (S S' : static_env) (rcd : read_record) :
  (∀ (id : code_id) (sl : list (value_slot * value)),
     closure_of S cl = Some (id, sl) -> RCH b f id) ->
  (∀ (id : code_id) (ci : code_info),
     RCH b f id -> CS id = Some ci ->
     ci_plain ci ∧ ci_never ci = true) ->
  (∀ sh : call_shape,
     shape_of_closure_call S cl kind vs ra rta = Some sh ->
     ∃ (cl0 : value) (c : code) (vs0 : list value) (aa : arity),
       sh = Full_call cl0 c vs0 aa) ->
  statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  match
    run_call (fun p => apply_cont_value r [p] S empty_heap rcd)
      (shape_of_closure_call S cl kind vs ra rta) rta r x S empty_heap rcd
  with
  | Undefined => True
  | Exit _ _ _ _ => False
  | Step s1 =>
    ∃ (cc cc' : code) (hv hv' : env) (ci : code_info),
      s1 = State (code_body cc) hv
             [(code_return_continuation cc, r);
              (code_exn_continuation cc, x)]
             S empty_heap rcd
      ∧ run_call (fun p => apply_cont_value r' [p] S' empty_heap rcd)
          (shape_of_closure_call S' cl kind vs ra rta) rta r' x' S'
          empty_heap rcd
        = Step (State (code_body cc') hv'
                  [(code_return_continuation cc, r');
                   (code_exn_continuation cc, x')]
                  S' empty_heap rcd)
      ∧ env_rel_f M CH CV hv hv'
      ∧ code_carriers_ok CV KS cc
      ∧ rv M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK) (code_body cc)
          (code_body cc')
      ∧ ci_never ci = true
  end.
Proof.
  intros Hrch Hmy Hfull Hst.
  pose proof (closure_shape_rel S S' cl kind vs ra rta
                (fun id sl ci H1 H2 =>
                   proj2 (proj1 (Hmy id ci (Hrch id sl H1) H2))) Hst)
    as Hsh.
  destruct (shape_of_closure_call S cl kind vs ra rta) as [sh | ] eqn:E;
    [ | exact I ].
  destruct (Hfull sh eq_refl) as (cl0 & c & vs0 & aa & ->).
  destruct Hsh
    as (called & sl & c' & ci & Hcl & -> & Hframe & Hco & Hbody & Hsh).
  rewrite Hsh. cbn [run_call].
  destruct (Hmy called ci (Hrch called sl Hcl) (proj1 Hframe))
    as [[Hnone Hpl] Hnv].
  assert (Hclass : class_rel (ci_my_closure ci) cl cl)
    by (rewrite Hnone; reflexivity).
  pose proof (call_code_entered called ci c c' cl cl vs0 aa rta r r' x x'
                S S' rcd Hframe Hco Hbody Hclass (proj1 Hst) Hpl)
    as Hentered.
  destruct (call_code cl c vs0 aa rta r x S empty_heap rcd) as [s1 | | ];
    [ | contradiction | exact I ].
  destruct Hentered as (hv & hv' & -> & Hcall & Hrel).
  exists c, c', hv, hv', ci.
  split; [ reflexivity | split; [ exact Hcall | ] ].
  split; [ exact Hrel | split; [ exact Hco | ] ].
    split; [ exact Hbody | exact Hnv ].
Qed.

(* A call of code that never returns ([never_ok]), the second run
   returning to [k2]: both runs enter related code, the frames of their
   return continuations unrelated. *)
Lemma never_entered (ap : apply_expr) (k2 : continuation) (vars vars' : env)
    (conts conts' : cont_env) (S S' : static_env) (rcd : read_record) :
  never_ok M CH CS RCH ap ->
  env_rel_c M CH vars vars' -> statics_rel_v M CH CS RCH W REM CV KS DK S S' ->
  flow_ok (State (Apply ap) vars conts S empty_heap rcd) ->
  match step (State (Apply ap) vars conts S empty_heap rcd) with
  | Undefined => True
  | Exit _ _ _ _ => False
  | Step s1 =>
    ∃ (cc cc' : code) (hv hv' : env) (extra : list value) (ci : code_info),
      s1 = State (code_body cc) hv
             [(code_return_continuation cc,
               resolve (ap_continuation ap) conts);
              (code_exn_continuation cc,
               with_extra_args (resolve (ap_exn_continuation ap) conts)
                 extra)]
             S empty_heap rcd
      ∧ step (State (Apply (with_continuation ap k2)) vars' conts' S'
                empty_heap rcd)
        = Step (State (code_body cc') hv'
                  [(code_return_continuation cc, resolve k2 conts');
                   (code_exn_continuation cc,
                    with_extra_args (resolve (ap_exn_continuation ap) conts')
                      extra)]
                  S' empty_heap rcd)
      ∧ env_rel_f M CH CV hv hv'
      ∧ code_carriers_ok CV KS cc
      ∧ rv M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK) (code_body cc)
          (code_body cc')
      ∧ ci_never ci = true
  end.
Proof.
  intros [(id & ci & Hok & Hnv) | (f & Hcallee & Hf & Hargs & Hextra & Hind)]
    Hvars Hst Hflow.
  - pose proof (call_entered ap k2 id ci vars vars' conts conts' S S' rcd Hok
                  Hvars Hst)
      as Hc.
    destruct (step (State (Apply ap) vars conts S empty_heap rcd))
      as [s1 | | ]; [ | exact Hc | exact I ].
    destruct Hc
      as (cc & cc' & hv & hv' & extra & Hs1 & Ht & Hrel & Hco & Hbody).
    exists cc, cc', hv, hv', extra, ci.
    split; [ exact Hs1 | split; [ exact Ht | ] ].
    split; [ exact Hrel | split; [ exact Hco | ] ].
    split; [ exact Hbody | exact Hnv ].
  - assert (Hfv : eval_simple vars (Var f) = eval_simple vars' (Var f))
      by exact (plain_simple_eval M vars vars' (Var f) (proj1 Hvars) Hf).
    rewrite !step_apply.
    change (exn_extra_simples (with_continuation ap k2))
      with (exn_extra_simples ap).
    cbn [with_continuation ap_callee ap_call_kind ap_args ap_continuation
         ap_exn_continuation ap_args_arity ap_return_arity].
    rewrite Hcallee, <- Hfv.
    rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hargs).
    rewrite <- (plain_simples_eval M vars vars' _ (proj1 Hvars) Hextra).
    cbn [eval_simple].
    destruct (lookup f vars) as [v | ] eqn:Hv; [ | exact I ].
    destruct (eval_simples vars (ap_args ap)) as [vs | ]; [ | exact I ].
    destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ];
      [ | exact I ].
    destruct (Hflow ap f v eq_refl Hcallee Hv) as [Hpa Hrch].
    cbn [state_statics] in Hpa, Hrch.
    set (r := resolve (ap_continuation ap) conts).
    set (x := with_extra_args (resolve (ap_exn_continuation ap) conts)
                extra).
    set (r' := resolve k2 conts').
    set (x' := with_extra_args (resolve (ap_exn_continuation ap) conts')
                 extra).
    unfold call_function, ind_never in *.
    assert (Hgen :
      ∀ (b : bool) (cl : value) (kind : call_kind) (vs0 : list value)
        (ra : arity),
        (∀ (id : code_id) (sl : list (value_slot * value)),
           closure_of S cl = Some (id, sl) -> RCH b f id) ->
        (∀ (id : code_id) (ci : code_info),
           RCH b f id -> CS id = Some ci ->
           ci_plain ci ∧ ci_never ci = true) ->
        (∀ sh : call_shape,
           shape_of_closure_call S cl kind vs0 ra (ap_return_arity ap)
           = Some sh ->
           ∃ (cl0 : value) (c : code) (vs1 : list value) (aa : arity),
             sh = Full_call cl0 c vs1 aa) ->
        match
          run_call (fun p => apply_cont_value r [p] S empty_heap rcd)
            (shape_of_closure_call S cl kind vs0 ra (ap_return_arity ap))
            (ap_return_arity ap) r x S empty_heap rcd
        with
        | Undefined => True
        | Exit _ _ _ _ => False
        | Step s1 =>
          ∃ (cc cc' : code) (hv hv' : env) (extra0 : list value)
            (ci : code_info),
            s1 = State (code_body cc) hv
                   [(code_return_continuation cc, r);
                    (code_exn_continuation cc,
                     with_extra_args (resolve (ap_exn_continuation ap) conts)
                       extra0)]
                   S empty_heap rcd
            ∧ run_call (fun p => apply_cont_value r' [p] S' empty_heap rcd)
                (shape_of_closure_call S' cl kind vs0 ra
                   (ap_return_arity ap))
                (ap_return_arity ap) r' x' S' empty_heap rcd
              = Step (State (code_body cc') hv'
                        [(code_return_continuation cc, r');
                         (code_exn_continuation cc,
                          with_extra_args
                            (resolve (ap_exn_continuation ap) conts')
                            extra0)]
                        S' empty_heap rcd)
            ∧ env_rel_f M CH CV hv hv'
            ∧ code_carriers_ok CV KS cc
            ∧ rv M CH CS RCH W REM CV KS DK (code_dead ci cc ++ DK)
                (code_body cc) (code_body cc')
            ∧ ci_never ci = true
        end).
    { intros b cl kind vs0 ra Hr Hm Hfull.
      pose proof (never_closure_entered b f cl kind vs0 ra
                    (ap_return_arity ap) r r' x x' S S' rcd Hr Hm Hfull Hst)
        as H.
      destruct (run_call (fun p => apply_cont_value r [p] S empty_heap rcd)
                  (shape_of_closure_call S cl kind vs0 ra
                     (ap_return_arity ap))
                  (ap_return_arity ap) r x S empty_heap rcd)
        as [s1 | | ]; [ | exact H | exact I ].
      destruct H as (cc & cc' & hv & hv' & ci & Hs1 & Ht & Hrel & Hco
                     & Hbody & Hnv).
      exists cc, cc', hv, hv', extra, ci.
      split; [ exact Hs1 | split; [ exact Ht | ] ].
      split; [ exact Hrel | split; [ exact Hco | ] ].
    split; [ exact Hbody | exact Hnv ]. }
    destruct (ap_call_kind ap) as [id | | ids] eqn:Hkind;
      [ contradiction | | ].
    + (* Of unknown arity, with one group of arguments, of code with one
         parameter. *)
      destruct Hind as [Hone Hmy].
      destruct (ap_args_arity ap) as [ | g [ | g' rest]] eqn:Haa;
        try discriminate Hone.
      assert (Hone_param :
        ∀ (cl : value) (called : code_id) (sl : list (value_slot * value))
          (c : code),
          closure_of S (call_closure v) = Some (called, sl) ->
          lookup called (static_code S) = Some c ->
          code_is_tupled c = false ∧ length (code_params_arity c) = 1).
      { intros cl called sl c Hcl Hc.
        destruct (proj2 (proj2 Hst) called c Hc)
          as (c' & _ & ci & Hframe & _).
        pose proof Hframe as (Hci & _ & _ & _ & _ & _ & Htc & _ & Hlen
                              & _).
        split; [ exact Htc | ].
        destruct (Hmy called ci (proj2 (Hrch called sl) Hcl) Hci)
          as (_ & _ & H1). rewrite Hlen. exact H1. }
      unfold shape_of_call.
      destruct (partial_application_of v) as [[[cl applied] aa0] | ]
        eqn:Hpv.
      * apply partial_application_of_some in Hpv. subst v.
        cbn beta iota.
        destruct (kinds_eqb (map kind_of_value vs) (unarize [g]));
          [ | exact I ].
        apply (Hgen false cl).
        -- intros id sl Hcl. exact (proj2 (Hrch id sl) Hcl).
        -- intros id ci H1 H2. destruct (Hmy id ci H1 H2) as (Hn & Hv' & _).
           exact (conj Hn Hv').
        -- intros sh Hsh. apply (closure_call_full _ _ _ _ _ _ sh Hsh).
           intros called sl c Hcl Hc.
           destruct (Hone_param cl called sl c Hcl Hc) as [Htc Hlen].
           split; [ exact Htc | ].
           destruct (Hpa cl applied aa0 eq_refl)
             as (called' & sl' & c' & Hcl' & Hc' & Hlt).
           cbn [call_closure partial_application_of] in Hcl.
           rewrite Hcl in Hcl'. injection Hcl' as <- _.
           rewrite Hc in Hc'. injection Hc' as <-.
           rewrite Hlen in Hlt |- *. rewrite length_app. cbn [length].
           destruct aa0; [ reflexivity | cbn [length] in Hlt; lia ].
      * assert (Hcc : call_closure v = v)
          by (unfold call_closure; rewrite Hpv; reflexivity).
        apply (Hgen false v).
        -- intros id sl Hcl. apply (proj2 (Hrch id sl)). rewrite Hcc.
           exact Hcl.
        -- intros id ci H1 H2. destruct (Hmy id ci H1 H2) as (Hn & Hv' & _).
           exact (conj Hn Hv').
        -- intros sh Hsh. apply (closure_call_full _ _ _ _ _ _ sh Hsh).
           intros called sl c Hcl Hc. rewrite <- Hcc in Hcl.
           destruct (Hone_param v called sl c Hcl Hc) as [Htc Hlen].
           split; [ exact Htc | rewrite Hlen; reflexivity ].
    + (* Of known arity. *)
      unfold shape_of_call. cbn beta iota.
      apply (Hgen true v).
      * intros id sl Hcl. exact (proj1 (Hrch id sl) Hcl).
      * exact Hind.
      * intros sh Hsh. exact (known_arity_full_shape S v ids vs _ _ sh Hsh).
Qed.

Lemma step_let_prim_statics (S S' : static_env) (hp : heap)
    (rd : read_record) (x : variable) (kind : flambda_kind) (p : prim)
    (args : list simple) (body : expr) (vars vars1 : env)
    (conts : cont_env) :
  static_values S' = static_values S ->
  step (State (Let x kind (Prim p args) body) vars conts S hp rd)
  = Step (State body vars1 conts S hp rd) ->
  step (State (Let x kind (Prim p args) body) vars conts S' hp rd)
  = Step (State body vars1 conts S' hp rd).
Proof.
  intros Hsv H. rewrite step_let_exec in H |- *.
  rewrite <- (exec_named_static_values S S' hp rd vars p args)
    by (intros vs0 sym _ _; rewrite Hsv; reflexivity).
  destruct (exec_named S hp rd vars (Prim p args)) as [[[w hp1] rd1] | ];
    [ | discriminate H ].
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate H ].
  injection H as H1 H2 H3. subst. reflexivity.
Qed.

Lemma step_let_simple_statics (S S' : static_env) (hp : heap)
    (rd : read_record) (x : variable) (kind : flambda_kind) (a : simple)
    (body : expr) (vars vars1 : env) (conts : cont_env) :
  step (State (Let x kind (Simple a) body) vars conts S hp rd)
  = Step (State body vars1 conts S hp rd) ->
  step (State (Let x kind (Simple a) body) vars conts S' hp rd)
  = Step (State body vars1 conts S' hp rd).
Proof.
  intros H. rewrite step_let_exec in H |- *. cbn [exec_named eval_named] in *.
  destruct (eval_simple vars a) as [w | ]; [ | discriminate H ].
  destruct (kind_eqb (kind_of_value w) kind); [ | discriminate H ].
  injection H as H1. subst. reflexivity.
Qed.

Lemma main_answered (s t : state) :
  related_main_v M CH CS RCH W REM CV KS DK s t -> flow_ok s ->
  PGP.step_rem_ok REM s ->
  answered (related_v M CH CS RCH W REM CV KS DK) eq measure s t.
Proof.
  destruct s as [p vars conts S hp rcd],
    t as [q vars' conts' S' hp' rcd'].
  intros (D & Hrr & Hvarsf & Hconts & Hst & Hhp & Hhp' & Hrcd) Hflow Hrem.
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads] in *.
  subst hp hp' rcd'. unfold answered.
  pose proof (proj1 Hvarsf) as Hvars.
  destruct Hrr as
    [D0 x kind d body body' Hx Hd Hnh Hbody
    | D0 x kind slot decls vs body body' Hx Hvs Hbody
    | D0 x d fields ls body body' Hfields Hxc Hxv Hxf Hl Hoff Hbody
    | D0 x y fields fields_y pairs body body' Hfields Hxc Hxv Hxf Hy Hne Hl
        Hbody
    | D0 x d f s y fields fields_y nested pairs body body' Hfields Hxc Hxv
        Hxf Hread Hs Hy Hne Hin Hl Hbody
    | D0 x kind d f s y v fields body body' Hx Hread Hs Hfields Hin Hbody
    | D0 x r decls vs body body' Hxr Hdecls Hok Hnd Hbody
    | D0 x kind d w s y r sl body body' Hx Hd Hs Hyr Hin Hbody
    | D0 x d w s y r fields nested pairs body body' Hfields Hxc Hxv Hxf Hd
        Hs Hyr Hin Hl Hbody
    | D0 bs bs' body body' Hbs Hbody
    | D0 k ps md h h' body body' Hps Hh Hbody
    | D0 hs hs' body body' Hhs Hbody
    | D0 ac Hac Hk
    | D0 scrutinee arms Hscrutinee Harms Hks
    | D0
    | D0 ap id ci args' aa' Hkind Hci Hcallee Hargs Hextra Hlen Hk Hke Hnk
        Hnke
    | D0 ap f Hcallee Hf Hind Hargs Hextra Hk Hke Hnk Hnke
    | D0 ap k Hok Hk Hke Hnke
    | D0 ap w wps wmd Hok Hw Hke Hnke
    | D0 ap wc cps cmd hb w wps wmd Hok Hwc Hw Hke Hnke
    | D0 k h body body' Hnk Hbody
    | D0 ap id ci args' aa' k wc cps cmd cargs w wps wmd wargs Hok Hwc Hw
        Hk Hke Hnk Hnke HW Hwrap
    | D0 ap f Hcallee Hf Hkind Hmy Hargs Hextra Hk Hke Hnk Hnke
    | D0 x kind tag args shs body body' Hxs Hargs Hbody
    | D0 x kind bk mut field y shs body body' Hys Hx Hbody
    | D0 x kind y shs shs' body body' Hys Hxs Hsheq Hbody ].
  - (* A [Let] of both. *)
    rewrite step_let_exec,
      (named_plain_exec_c S S' empty_heap rcd vars vars' d (proj1 Hst)
         (proj1 Hvars) Hd).
    destruct (exec_named S' empty_heap rcd vars' d)
      as [[[w hp1] rcd1] | ] eqn:Hw; [ | exact I ].
    destruct (exec_named_empty_heap S' rcd vars' d w hp1 rcd1 Hnh Hw)
      as (_ & -> & ->).
    destruct (kind_eqb (kind_of_value w) kind) eqn:Hk; [ | exact I ].
    right. left. eexists.
    split; [ rewrite step_let_exec, Hw, Hk; reflexivity | ].
    left; exists D0; split; [ exact Hbody | ].
    split; [ exact (env_rel_f_bind _ _ x w Hvarsf Hx) | ].
    split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
  - (* A plain set of closures. *)
    rewrite step_let_exec. cbn [exec_named eval_named].
    rewrite (plain_slots_eval vars vars' vs (proj1 Hvars) Hvs).
    destruct (lookup slot decls) as [code | ] eqn:Hcode; [ | exact I ].
    destruct (eval_value_slots vars' vs) as [vs1 | ] eqn:Hvs1; [ | exact I ].
    cbn. destruct (kind_eqb Value kind) eqn:Hk; [ | exact I ].
    right. left. eexists.
    split; [ rewrite step_let_exec; cbn [exec_named eval_named];
             rewrite Hcode, Hvs1; cbn; rewrite Hk; reflexivity | ].
    left; exists D0; split; [ exact Hbody | ].
    split; [ exact (env_rel_f_bind _ _ x _ Hvarsf Hx) | ].
    split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
  - (* The allocation of an unboxed variable. *)
    rewrite step_let_exec.
    destruct (exec_named S empty_heap rcd vars d) as [[[w hp1] rcd1] | ]
      eqn:Hxw; [ | exact I ].
    destruct (exec_named_empty_heap S rcd vars d w hp1 rcd1 Hoff Hxw)
      as (Hw & -> & ->).
    destruct (kind_eqb (kind_of_value w) Value) eqn:Hk; [ | exact I ].
    destruct (lets_case_c vars vars' x fields w (concat ls) body' conts' S'
                empty_heap rcd Hvarsf Hfields Hxc Hxv)
      as (vars1 & Hrun & Hrel).
    + clear -Hl. induction Hl as [ | [f u] l fields ls Hfu _ IH];
        [ reflexivity | ].
      cbn [concat]. rewrite map_app, IH. unfold leaf_variables.
      rewrite leaves_cons, map_app. f_equal.
      destruct u as [v | nested]; cbn [alloc_entry] in Hfu.
      * destruct Hfu as (kind & s & -> & _). reflexivity.
      * destruct Hfu as (b & fb & pairs & _ & _ & _ & Hpairs & ->).
        rewrite pairs_lets_variables.
        destruct (pairs_spec _ _ _ _ Hpairs) as (_ & _ & Hc & _).
        rewrite Hc. reflexivity.
    + intros v kind s v' Hin Hv' ->.
      destruct (forall2_concat_in _ _ _ _ Hl Hin)
        as ([f u] & l0 & _ & Hent & Hin0).
      destruct u as [v0 | nested]; cbn [alloc_entry] in Hent.
      * destruct Hent as (kind0 & s0 & -> & _ & Hplain).
        destruct Hin0 as [Heq | []]. injection Heq as <- <- ->.
        simpl in Hplain. apply plain_variable_iff in Hplain as [_ Hnot].
        pose proof (field_variables_in M x fields v' Hfields Hv') as Hfv.
        apply among_In in Hfv. rewrite Hfv in Hnot. discriminate.
      * destruct Hent as (b & fb & pairs & _ & Hb & Hxb & Hpairs & ->).
        apply in_pairs_lets in Hin0 as (v'' & Heq & Hin').
        injection Heq as <-.
        destruct (pairs_spec _ _ _ _ Hpairs) as (Ha & _).
        destruct (Ha v v' kind Hin') as (p & _ & Hp').
        exact (leaves_apart M M_distinct b x fb fields v' Hb Hfields
                 (not_eq_sym Hxb) (upath_leaf_in fb p v' kind Hp') Hv').
    + intros v kind s Hin.
      destruct (forall2_concat_in _ _ _ _ Hl Hin)
        as ([f u] & l0 & _ & Hent & Hin0).
      destruct u as [v0 | nested]; cbn [alloc_entry] in Hent.
      * destruct Hent as (kind0 & s0 & -> & Hf & Hplain).
        destruct Hin0 as [Heq | []]. injection Heq as <- <- <-.
        destruct (alloc_field_eval S vars d w f kind0 s0 Hw Hf)
          as (w' & Hs & _ & Hkw).
        exists w'. split; [ | exact Hkw ].
        rewrite <- (plain_simple_eval M vars vars' s0 (proj1 Hvars) Hplain).
        exact Hs.
      * destruct Hent as (b & fb & pairs & Hf & Hb & Hxb & Hpairs & ->).
        destruct (alloc_field_eval S vars d w f Value (Var b) Hw Hf)
          as (wb & Hs & _ & _).
        simpl in Hs.
        destruct (pairs_hold vars' nested fb wb pairs Hpairs
                    (proj2 (proj1 Hvars) b fb wb Hb Hs))
          as (_ & Hseconds & _).
        apply in_pairs_lets in Hin0 as (v' & -> & Hin').
        destruct (Hseconds v v' kind Hin') as [_ (w' & Hl' & Hk')].
        exists w'. split; [ exact Hl' | exact Hk' ].
    + intros p v k Hpath.
      apply upath_unboxed_inv in Hpath as (f & u & p0 & -> & Hfu & Hp0).
      destruct (forall2_in_both _ _ _ _ Hl Hfu) as (l0 & Hl0 & Hent).
      destruct u as [v0 | nested]; cbn [alloc_entry] in Hent.
      * apply upath_not_unboxed_inv in Hp0 as (-> & -> & ->).
        destruct Hent as (kind0 & s0 & -> & Hf & Hplain).
        pose proof (alloc_field_kind d f kind0 s0 Hf) as Hk0. subst kind0.
        destruct (alloc_field_eval S vars d w f (field_kind f) s0 Hw Hf)
          as (w' & Hs & Hfw & _).
        exists s0, w'. split; [ exact (in_concat_of _ _ _ Hl0 (or_introl
                                                       eq_refl)) | ].
        split; [ rewrite <- (plain_simple_eval M vars vars' s0 (proj1 Hvars)
                               Hplain);
                 exact Hs | ].
        cbn [path_value]. rewrite Hfw. reflexivity.
      * destruct Hent as (b & fb & pairs & Hf & Hb & Hxb & Hpairs & ->).
        destruct (alloc_field_eval S vars d w f Value (Var b) Hw Hf)
          as (wb & Hs & Hfw & _).
        simpl in Hs.
        destruct (pairs_hold vars' nested fb wb pairs Hpairs
                    (proj2 (proj1 Hvars) b fb wb Hb Hs))
          as (_ & _ & Hpaths).
        destruct (Hpaths p0 v k (upath_unboxed_kind _ Value _ _ _ _ Hp0))
          as (v' & w' & Hin' & Hl' & Hpw).
        exists (Var v'), w'.
        split; [ exact (in_concat_of _ _ _ Hl0
                          (pairs_in_lets pairs v v' k Hin')) | ].
        split; [ exact Hl' | ]. cbn [path_value]. rewrite Hfw. exact Hpw.
    + apply (run_answer (related_v M CH CS RCH W REM CV KS DK) _ _ _ _
               (length (concat ls))
               Hrun).
      * left; exists D0; split; [ exact Hbody | split; [ exact Hrel | ] ].
        split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
      * intros _. unfold measure. simpl. lia.
  - (* An alias of an unboxed variable. *)
    rewrite step_let_simple. cbn [eval_simple].
    destruct (lookup y vars) as [w | ] eqn:Hw; [ | exact I ].
    destruct (kind_eqb (kind_of_value w) Value) eqn:Hk; [ | exact I ].
    destruct (pairs_hold vars' fields fields_y w pairs Hl
                (proj2 (proj1 Hvars) y fields_y w Hy Hw))
      as (Hfirsts & Hseconds & Hpaths).
    destruct (lets_case_c vars vars' x fields w (pairs_lets pairs) body'
                conts' S' empty_heap rcd Hvarsf Hfields Hxc Hxv)
      as (vars1 & Hrun & Hrel).
    + rewrite pairs_lets_variables. exact Hfirsts.
    + intros v kind s v' Hin Hv' ->.
      apply in_pairs_lets in Hin as (v'' & Heq & Hin). injection Heq as <-.
      destruct (Hseconds v v' kind Hin) as [Hleaf _].
      exact (leaves_apart M M_distinct y x fields_y fields v' Hy Hfields
               (not_eq_sym Hne) Hleaf Hv').
    + intros v kind s Hin.
      apply in_pairs_lets in Hin as (v' & -> & Hin).
      destruct (Hseconds v v' kind Hin) as [_ (w' & Hl' & Hk')].
      exists w'. split; [ exact Hl' | exact Hk' ].
    + intros p v k Hpath.
      destruct (Hpaths p v k Hpath) as (v' & w' & Hin & Hl' & Hpw).
      exists (Var v'), w'.
      split; [ exact (pairs_in_lets pairs v v' k Hin) | ].
      split; [ exact Hl' | exact Hpw ].
    + apply (run_answer (related_v M CH CS RCH W REM CV KS DK) _ _ _ _
               (length (pairs_lets pairs)) Hrun).
      * left; exists D0; split; [ exact Hbody | split; [ exact Hrel | ] ].
        split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
      * intros _. unfold measure. simpl. lia.
  - (* The load of a field unboxed in turn. *)
    rewrite step_let_exec.
    destruct (exec_named S empty_heap rcd vars d) as [[[r0 hp1] rcd1] | ]
      eqn:Hxr; [ | exact I ].
    destruct (exec_named_empty_heap S rcd vars d r0 hp1 rcd1
                (read_not_heap d f s Hread) Hxr)
      as (Hr & -> & ->).
    destruct (kind_eqb (kind_of_value r0) Value) eqn:Hk; [ | exact I ].
    destruct (read_eval S vars d f s r0 Hread Hr)
      as (w0 & Hw0 & Hnc & Hfield).
    destruct Hs as [-> | (k & ->)];
      [ | simpl in Hw0; injection Hw0 as <-; exfalso; exact (Hnc _ eq_refl) ].
    simpl in Hw0.
    pose proof (fields_hold_nested vars' fields_y nested f w0 r0
                  (proj2 (proj1 Hvars) y fields_y w0 Hy Hw0) Hin Hfield)
      as Hhold.
    destruct (pairs_hold vars' fields nested r0 pairs Hl Hhold)
      as (Hfirsts & Hseconds & Hpaths).
    destruct (lets_case_c vars vars' x fields r0 (pairs_lets pairs) body'
                conts' S' empty_heap rcd Hvarsf Hfields Hxc Hxv)
      as (vars1 & Hrun & Hrel).
    + rewrite pairs_lets_variables. exact Hfirsts.
    + intros v kind0 s v' Hin0 Hv' ->.
      apply in_pairs_lets in Hin0 as (v'' & Heq & Hin0).
      injection Heq as <-.
      destruct (Hseconds v v' kind0 Hin0) as [Hleaf _].
      exact (leaves_apart M M_distinct y x fields_y fields v' Hy Hfields
               (not_eq_sym Hne)
               (leaves_unboxed_in Value fields_y f (Unboxed nested) v' Hin
                  Hleaf)
               Hv').
    + intros v kind0 s Hin0.
      apply in_pairs_lets in Hin0 as (v' & -> & Hin0).
      destruct (Hseconds v v' kind0 Hin0) as [_ (w' & Hl' & Hk')].
      exists w'. split; [ exact Hl' | exact Hk' ].
    + intros p v k0 Hpath.
      destruct (Hpaths p v k0 Hpath) as (v' & w' & Hin0 & Hl' & Hpw).
      exists (Var v'), w'.
      split; [ exact (pairs_in_lets pairs v v' k0 Hin0) | ].
      split; [ exact Hl' | exact Hpw ].
    + apply (run_answer (related_v M CH CS RCH W REM CV KS DK) _ _ _ _
               (length (pairs_lets pairs)) Hrun).
      * left; exists D0; split; [ exact Hbody | split; [ exact Hrel | ] ].
        split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
      * intros _. unfold measure. simpl. lia.
  - (* A read of a field. *)
    rewrite step_let_exec.
    destruct (exec_named S empty_heap rcd vars d) as [[[r0 hp1] rcd1] | ]
      eqn:Hxr; [ | exact I ].
    destruct (exec_named_empty_heap S rcd vars d r0 hp1 rcd1
                (read_not_heap d f s Hread) Hxr)
      as (Hr & -> & ->).
    destruct (kind_eqb (kind_of_value r0) kind) eqn:Hk; [ | exact I ].
    destruct (read_eval S vars d f s r0 Hread Hr)
      as (w0 & Hw0 & Hnc & Hfield).
    destruct Hs as [-> | (k & ->)];
      [ | simpl in Hw0; injection Hw0 as <-; exfalso; exact (Hnc _ eq_refl) ].
    simpl in Hw0.
    assert (Hp : upath Value (Unboxed fields) [f] v (field_kind f))
      by (econstructor; [ exact Hin | constructor ]).
    destruct (proj2 (proj1 Hvars) y fields w0 Hfields Hw0 [f] v _ Hp)
      as (w' & Hpw & Hv & _).
    cbn [path_value] in Hpw.
    destruct (field_value f w0) as [w1 | ] eqn:Hfw; [ | discriminate Hpw ].
    injection Hpw as <-.
    rewrite <- (Hfield w1 eq_refl) in Hv.
    right. left. eexists. split.
    + rewrite step_let_simple. cbn [eval_simple]. rewrite Hv, Hk.
      reflexivity.
    + left; exists D0; split; [ exact Hbody | ].
      split; [ exact (env_rel_f_bind _ _ x r0 Hvarsf Hx) | ].
      split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
  - (* A set whose representation changes. *)
    rewrite step_let_exec. cbn [exec_named eval_named].
    destruct (lookup (cr_current r) decls) as [code | ] eqn:Hcode;
      [ | exact I ].
    destruct (eval_value_slots vars vs) as [vs1 | ] eqn:Hvs1; [ | exact I ].
    destruct (new_slots_eval vars vars' r vs vs1 (proj1 Hvars) Hok Hnd Hvs1)
      as (vs2 & Hvs2 & Hslots).
    cbn. right. left. eexists. split.
    + rewrite step_let_exec. cbn [exec_named eval_named].
      rewrite Hdecls, Hvs2. reflexivity.
    + left; exists D0; split; [ exact Hbody | ].
      split; [ | split; [ exact Hconts | split; [ exact Hst | repeat split ]]].
      apply (env_rel_f_bind_changed vars vars' x r _ _ Hvarsf Hxr).
      apply (set_crel_exact vars' r decls vs vs1 vs2 code Hcode);
        [ rewrite Hdecls, Hcode; reflexivity | exact Hok | exact Hnd
        | exact Hvs2 | exact Hslots ].
  - (* A read of a new slot. *)
    rewrite step_let_exec.
    destruct (exec_named S empty_heap rcd vars d) as [[[r0 hp1] rcd1] | ]
      eqn:Hxr; [ | exact I ].
    destruct (exec_named_empty_heap S rcd vars d r0 hp1 rcd1
                (slot_read_not_heap d w s Hd) Hxr)
      as (Hr & -> & ->).
    destruct (kind_eqb (kind_of_value r0) kind) eqn:Hk; [ | exact I ].
    destruct (slot_read_var S vars d w s r0 Hd Hr) as (v1 & Hv1).
    destruct Hs as [-> | (k & ->)];
      [ | rewrite (slot_read_const S vars d w _ Hd) in Hr; discriminate Hr ].
    cbn [eval_simple] in Hv1.
    destruct (proj2 Hvars y r v1 Hyr Hv1) as (v2 & Hv2 & Hc).
    destruct (slot_read_crel S S' vars d w (Var y) y r v1 v2 r0 Hd
                (or_introl eq_refl) Hv1 (proj1 Hc) Hr)
      as (vs' & Hholds & Hproj).
    pose proof (Hholds _ Hin) as Hsl. cbn [slot_holds] in Hsl.
    right. left. eexists. split.
    + rewrite step_let_exec, exec_named_proj,
        (eval_proj_from S' vars' _ sl y v2 Hv2), Hproj, Hsl, Hk.
      reflexivity.
    + left; exists D0; split; [ exact Hbody | ].
      split; [ exact (env_rel_f_bind _ _ x r0 Hvarsf Hx) | ].
      split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
  - (* The reads of the new slots of an unboxed value. *)
    rewrite step_let_exec.
    destruct (exec_named S empty_heap rcd vars d) as [[[r0 hp1] rcd1] | ]
      eqn:Hxr; [ | exact I ].
    destruct (exec_named_empty_heap S rcd vars d r0 hp1 rcd1
                (slot_read_not_heap d w s Hd) Hxr)
      as (Hr & -> & ->).
    destruct (kind_eqb (kind_of_value r0) Value) eqn:Hk; [ | exact I ].
    destruct (slot_read_var S vars d w s r0 Hd Hr) as (v1 & Hv1).
    destruct Hs as [-> | (k & ->)];
      [ | rewrite (slot_read_const S vars d w _ Hd) in Hr; discriminate Hr ].
    cbn [eval_simple] in Hv1.
    destruct (proj2 Hvars y r v1 Hyr Hv1) as (v2 & Hv2 & Hc).
    destruct (slot_read_crel S S' vars d w (Var y) y r v1 v2 r0 Hd
                (or_introl eq_refl) Hv1 (proj1 Hc) Hr)
      as (vs' & Hholds & Hproj).
    pose proof (Hholds _ Hin) as Hhold. cbn [slot_holds] in Hhold.
    destruct (pairs_hold vs' fields nested r0 pairs Hl Hhold)
      as (Hfirsts & Hseconds & Hpaths).
    destruct (proj_lets_case vars vars' x y fields r0 (current_slot r) pairs
                body' conts' S' empty_heap rcd Hvarsf Hfields Hxc Hxv Hfirsts)
      as (vars1 & Hrun & Hrel).
    + intros Hin'.
      pose proof (field_variables_in M x fields y Hfields Hin') as Hfv.
      apply among_In in Hfv. rewrite (CH_fresh y r Hyr) in Hfv.
      discriminate Hfv.
    + intros v s0 k Hin0.
      destruct (Hseconds v s0 k Hin0) as [_ (w' & Hl' & Hk')].
      exists w'. rewrite (eval_proj_from S' vars' _ s0 y v2 Hv2), Hproj.
      split; assumption.
    + intros p v k Hp.
      destruct (Hpaths p v k Hp) as (s0 & w' & Hin0 & Hl' & Hpw).
      exists s0, w'. split; [ exact Hin0 | ].
      rewrite (eval_proj_from S' vars' _ s0 y v2 Hv2), Hproj.
      split; assumption.
    + apply (run_answer (related_v M CH CS RCH W REM CV KS DK) _ _ _ _
               (length pairs)
               Hrun).
      * left; exists D0; split; [ exact Hbody | split; [ exact Hrel | ] ].
        split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
      * intros _. unfold measure. simpl. lia.
  - (* A [Let_static]. *)
    rewrite step_let_static.
    destruct (eval_static_bindings vars bs S) as [S1 | ] eqn:Hev;
      [ | exact I ].
    destruct (bindings_eval_rel bs bs' Hbs vars vars' S S' S1 Hvars Hst Hev)
      as (S1' & Hev' & Hst1).
    right. left. eexists.
    split; [ rewrite step_let_static, Hev'; reflexivity | ].
    left; exists D0; split; [ exact Hbody | split; [ exact Hvarsf | ] ].
    split; [ exact Hconts | split; [ exact Hst1 | repeat split ] ].
  - (* A non-recursive [Let_cont]. *)
    rewrite step_let_cont_non_recursive. right. left. eexists.
    split; [ rewrite step_let_cont_non_recursive; reflexivity | ].
    left. exists (without [k] D0).
    split; [ exact Hbody | split; [ exact Hvarsf | ] ].
    split; [ | split; [ exact Hst | repeat split ] ].
    intros k0 Hk0. cbn [state_conts]. unfold resolve. rewrite !lookup_cons.
    destruct (Pos.eqb k0 k) eqn:E.
    + apply Pos.eqb_eq in E. subst k0.
      apply (cont_rel_v_closure M CH CS RCH W REM CV KS DK (KS k) D0 ps md h
               h' vars vars' conts conts' [] [] Hps); cbn [map];
        rewrite ?without_nil;
        [ exact Hh | exact Hvarsf | exact Hconts | constructor ].
    + apply Hconts. intros H. apply Hk0. apply in_without_iff.
      split; [ exact H | ]. intros [He | []]. subst k0.
      rewrite Pos.eqb_refl in E. discriminate E.
  - (* A recursive [Let_cont]. *)
    rewrite step_let_cont_recursive.
    destruct (handlers_bind_statics hs) eqn:Hb; [ exact I | ].
    assert (Hb' : handlers_bind_statics hs' = false).
    { destruct (handlers_bind_statics hs') eqn:E; [ | reflexivity ].
      rewrite (proj2 (proj2 (proj1 (proj2 rv_shape) _ hs hs' Hhs)) E) in Hb.
      discriminate Hb. }
    right. left. eexists. split.
    { rewrite step_let_cont_recursive, Hb'. reflexivity. }
    left. exists (without (map fst hs) D0).
    split; [ exact Hbody | split; [ exact Hvarsf | ] ].
    split; [ apply rec_closures_rel; assumption | ].
    split; [ exact Hst | repeat split ].
  - (* An [Apply_cont]. *)
    rewrite step_apply_cont.
    destruct (eval_simples vars (ac_args ac)) as [vs | ] eqn:Hvs;
      [ | exact I ].
    destruct (eval_args_shapes vars vars' Hvarsf (ac_args ac)
                (KS (ac_continuation ac)) vs Hac Hvs)
      as (vs' & Hvs' & Hfit).
    unfold apply_continuation.
    unfold PGP.step_rem_ok in Hrem.
    cbn [state_expr state_vars state_conts state_statics] in Hrem.
    pose proof (cont_answered _ _ _ vs vs' S S' rcd
                  (resolve_rel D0 conts conts' (ac_continuation ac) Hconts
                     Hk)
                  Hfit Hst (Hrem vs Hvs))
      as Ha.
    destruct (apply_cont_value (resolve (ac_continuation ac) conts) vs S
                empty_heap rcd)
      as [s1 | k ws hp1 rd1 | ] eqn:Happ; [ | | exact I ].
    + destruct Ha as (t1 & Ht1 & Hrel). right. left. exists t1.
      split; [ | exact Hrel ].
      rewrite step_apply_cont, Hvs'. unfold apply_continuation. exact Ht1.
    + exists ws, rd1. split; [ | reflexivity ].
      rewrite step_apply_cont, Hvs'. unfold apply_continuation. exact Ha.
  - (* A [Switch]. *)
    rewrite step_switch.
    destruct (eval_simple vars scrutinee) as [v | ] eqn:Hv; [ | exact I ].
    destruct (naked_immediate_of_value v) as [i | ] eqn:Hi; [ | exact I ].
    destruct (find_arm i arms) as [ac | ] eqn:Harm; [ | exact I ].
    right. left. eexists. split.
    + rewrite step_switch,
        <- (plain_simple_eval M vars vars' scrutinee (proj1 Hvars)
              Hscrutinee),
        Hv, Hi, Harm.
      reflexivity.
    + left. exists D0. split; [ | split; [ exact Hvarsf | ] ].
      * destruct (find_arm_in i arms ac Harm) as (d & Hin).
        constructor; [ exact (Harms _ Hin) | exact (Hks _ Hin) ].
      * split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
  - (* [Invalid]. *)
    rewrite step_invalid. exact I.
  - (* A call. *)
    pose proof (call_entered_u ap (with_args ap args' aa') id ci vars vars'
                  conts conts' S S' rcd Hkind Hci Hcallee Hextra Hlen eq_refl
                  eq_refl eq_refl eq_refl eq_refl Hargs Hvars Hst)
      as Hc.
    destruct (step (State (Apply ap) vars conts S empty_heap rcd))
      as [s1 | | ]; [ | contradiction | exact I ].
    destruct Hc
    as (cc & cc' & hv & hv' & extra & -> & Ht & Hrel & Hco & Hcbody).
    right. left. eexists. split; [ exact Ht | ].
    left. exists (code_dead ci cc ++ DK).
    split; [ exact Hcbody | split; [ exact Hrel | ] ].
    split; [ | split; [ exact Hst | repeat split ] ].
    apply code_conts_rel;
      [ exact Hco | intros _; exact (resolve_rel0 _ _ _ _ Hconts Hk Hnk)
      | apply cont_rel_with_extra;
        exact (resolve_rel0 _ _ _ _ Hconts Hke Hnke) ].
  - (* A call whose code is not known. *)
    pose proof (ind_call_step D0 ap f vars vars' conts conts' S S' rcd
                  Hcallee Hf Hind Hargs Hextra Hk Hke Hnk Hnke Hvars Hconts Hst
                  Hflow Hrem)
      as Hc.
    destruct (step (State (Apply ap) vars conts S empty_heap rcd))
      as [s1 | k ws hp1 rd1 | ]; [ | | exact I ].
    + destruct Hc as (t1 & Ht1 & Hrel). right. left. exists t1.
      split; [ exact Ht1 | exact Hrel ].
    + exists ws, rd1. split; [ exact Hc | reflexivity ].
  - (* A call of code that never returns. *)
    pose proof (never_entered ap k vars vars' conts conts' S S' rcd Hok
                  Hvars Hst Hflow)
      as Hc.
    destruct (step (State (Apply ap) vars conts S empty_heap rcd))
      as [s1 | | ]; [ | contradiction | exact I ].
    destruct Hc
      as (cc & cc' & hv & hv' & extra & ci & -> & Ht & Hrel & Hco & Hcbody
          & Hnv).
    right. left. eexists. split; [ exact Ht | ].
    left. exists (code_dead ci cc ++ DK).
    split; [ exact Hcbody | split; [ exact Hrel | ] ].
    split; [ | split; [ exact Hst | repeat split ] ].
    apply code_conts_rel;
      [ exact Hco | intros H; rewrite Hnv in H; discriminate H
      | apply cont_rel_with_extra;
        exact (resolve_rel0 _ _ _ _ Hconts Hke Hnke) ].
  - (* The same, the second run returning to a handler [Invalid]. *)
    pose proof (never_entered ap w vars vars' conts
                  ((w, Closure (Handler wps wmd Invalid) vars' conts' [])
                   :: conts')
                  S S' rcd Hok Hvars Hst Hflow)
      as Hc.
    destruct (step (State (Apply ap) vars conts S empty_heap rcd))
      as [s1 | | ]; [ | contradiction | exact I ].
    destruct Hc
      as (cc & cc' & hv & hv' & extra & ci & -> & Ht & Hrel & Hco & Hcbody
          & Hnv).
    right. right. right. eexists. exists 0. split.
    { exact (run_two _ _ _ (step_let_cont_non_recursive _ _ _ _ _ _ _ _) Ht). }
    left. exists (code_dead ci cc ++ DK).
    split; [ exact Hcbody | split; [ exact Hrel | ] ].
    split; [ | split; [ exact Hst | repeat split ] ].
    rewrite (resolve_other (ap_exn_continuation ap) w)
      by (intros He; exact (Hw (eq_sym He))).
    apply code_conts_rel;
      [ exact Hco | intros H; rewrite Hnv in H; discriminate H
      | apply cont_rel_with_extra;
        exact (resolve_rel0 _ _ _ _ Hconts Hke Hnke) ].
  - (* The same, the first run returning to a wrapper. *)
    rewrite step_let_cont_non_recursive. right. left. eexists.
    split; [ rewrite step_let_cont_non_recursive; reflexivity | ].
    left. exists (wc :: w :: D0).
    split; [ | split; [ exact Hvarsf | ] ].
    { apply (rv_call_never M CH CS RCH W REM CV KS DK _ ap w Hok);
        [ right; left; reflexivity | | exact Hnke ].
      intros [He | [He | He]];
        [ exact (Hwc He) | exact (Hw He) | exact (Hke He) ]. }
    split; [ | split; [ exact Hst | repeat split ] ].
    intros k0 Hk0. cbn [state_conts].
    rewrite (resolve_other k0 wc), (resolve_other k0 w);
      [ | intros ->; apply Hk0; right; left; reflexivity
        | intros ->; apply Hk0; left; reflexivity ].
    apply Hconts. intros H. apply Hk0. right. right. exact H.
  - (* A handler that only the first run binds. *)
    rewrite step_let_cont_non_recursive. right. right. left.
    split; [ unfold measure; simpl; lia | ].
    left. exists (k :: D0).
    split; [ exact Hbody | split; [ exact Hvarsf | ] ].
    split; [ | split; [ exact Hst | repeat split ] ].
    intros k0 Hk0. cbn [state_conts].
    rewrite (resolve_other k0 k) by (intros ->; apply Hk0; left; reflexivity).
    apply Hconts. intros H. apply Hk0. right. exact H.
  - (* A call that returns through a wrapper of each run: both bind their
       wrapper, and are at the call. *)
    rewrite step_let_cont_non_recursive. right. left. eexists.
    split; [ rewrite step_let_cont_non_recursive; reflexivity | ].
    right. left.
    exists (with_continuation ap wc), w, id, ci, args', aa'.
    cbn [state_expr state_vars state_conts state_statics state_heap
         state_reads].
    split; [ reflexivity | split; [ reflexivity | ] ].
    split; [ exact Hok | split; [ exact Hvarsf | ] ].
    split.
    { cbn [with_continuation ap_continuation]. rewrite !resolve_head.
      exact (cont_rel_v_wrap M CH CS RCH W REM CV KS DK [] cps cmd k cargs vars
               conts wps wmd wargs vars' conts' no_carriers_nil
               (resolve_rel0 _ _ _ _ Hconts Hk Hnk) Hvarsf HW Hwrap). }
    split.
    { cbn [with_continuation with_args ap_exn_continuation].
      rewrite (resolve_other (ap_exn_continuation ap) wc),
        (resolve_other (ap_exn_continuation ap) w)
        by (intros He; first [ exact (Hwc (eq_sym He))
                             | exact (Hw (eq_sym He)) ]).
      exact (resolve_rel0 _ _ _ _ Hconts Hke Hnke). }
    split; [ exact Hst | repeat split ].
  - (* A call that may over-apply. *)
    pose proof (over_call_step D0 ap f vars vars' conts conts' S S' rcd
                  Hcallee Hf Hkind Hmy Hargs Hextra Hk Hke Hnk Hnke Hvars Hconts
                  Hst Hflow Hrem)
      as Hc.
    destruct (step (State (Apply ap) vars conts S empty_heap rcd))
      as [s1 | k ws hp1 rd1 | ]; [ | | exact I ].
    + destruct Hc as (t1 & Ht1 & Hrel). right. left. exists t1.
      split; [ exact Ht1 | exact Hrel ].
    + exists ws, rd1. split; [ exact Hc | reflexivity ].
  - (* The [Let] of a block bound to a carrier. *)
    destruct (step
                (State
                   (Let x kind
                      (Prim (Variadic (Make_block (Block_kind_values tag)))
                         args)
                      body)
                   vars conts S empty_heap rcd))
      as [s1 | k0 ws hp1 rd1 | ] eqn:Hs; [ | | exact I ].
    + destruct (let_block_step_f S empty_heap rcd x kind tag args shs body
                  body' vars vars' conts conts' s1 Hvarsf Hxs Hargs Hs)
        as (w & w' & -> & Ht & Hrel).
      right. left. eexists.
      split; [ first [ exact (step_let_prim_statics S S' _ _ _ _ _ _ _ _ _ _
                                (proj1 Hst) Ht)
                     | exact (step_let_simple_statics S S' _ _ _ _ _ _ _ _ _
                                Ht) ] | ].
      left. exists D0. split; [ exact Hbody | split; [ exact Hrel | ] ].
      split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
    + exfalso. rewrite step_let_exec in Hs.
      destruct (exec_named _ _ _ _ _) as [[[? ?] ?] | ];
        [ destruct (kind_eqb _ _) | ]; discriminate Hs.
  - (* The [Let] of a load from a carrier. *)
    destruct (step
                (State
                   (Let x kind (Prim (Unary (Block_load bk mut field)) [Var y])
                      body)
                   vars conts S empty_heap rcd))
      as [s1 | k0 ws hp1 rd1 | ] eqn:Hs; [ | | exact I ].
    + destruct (let_load_step_f S empty_heap rcd x kind bk mut field y shs
                  body body' vars vars' conts conts' s1 Hvarsf Hys Hx Hs)
        as (w & w' & -> & Ht & Hrel).
      right. left. eexists.
      split; [ first [ exact (step_let_prim_statics S S' _ _ _ _ _ _ _ _ _ _
                                (proj1 Hst) Ht)
                     | exact (step_let_simple_statics S S' _ _ _ _ _ _ _ _ _
                                Ht) ] | ].
      left. exists D0. split; [ exact Hbody | split; [ exact Hrel | ] ].
      split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
    + exfalso. rewrite step_let_exec in Hs.
      destruct (exec_named _ _ _ _ _) as [[[? ?] ?] | ];
        [ destruct (kind_eqb _ _) | ]; discriminate Hs.
  - (* The [Let] of a carrier. *)
    destruct (step
                (State (Let x kind (Simple (Var y)) body) vars conts S
                   empty_heap rcd))
      as [s1 | k0 ws hp1 rd1 | ] eqn:Hs; [ | | exact I ].
    + destruct (let_alias_step_f S empty_heap rcd x kind y shs shs' body body'
                  vars vars' conts conts' s1 Hvarsf Hys Hxs Hsheq Hs)
        as (w & w' & -> & Ht & Hrel).
      right. left. eexists.
      split; [ first [ exact (step_let_prim_statics S S' _ _ _ _ _ _ _ _ _ _
                                (proj1 Hst) Ht)
                     | exact (step_let_simple_statics S S' _ _ _ _ _ _ _ _ _
                                Ht) ] | ].
      left. exists D0. split; [ exact Hbody | split; [ exact Hrel | ] ].
      split; [ exact Hconts | split; [ exact Hst | repeat split ] ].
    + exfalso. rewrite step_let_exec in Hs.
      destruct (exec_named _ _ _ _ _) as [[[? ?] ?] | ];
        [ destruct (kind_eqb _ _) | ]; discriminate Hs.
Qed.

(* Both runs at a call that returns through a wrapper of each: both enter
   related code, the frames of the wrappers related. *)
Lemma call_answered (s t : state) :
  related_call_v M CH CS RCH W REM CV KS DK s t ->
  answered (related_v M CH CS RCH W REM CV KS DK) eq measure s t.
Proof.
  destruct s as [p vars conts S hp rcd],
    t as [q vars' conts' S' hp' rcd'].
  intros (ap & k2 & id & ci & args' & aa' & Hp & Hq & Hok & Hvars & Hk & Hke
          & Hst & Hhp & Hhp' & Hrcd).
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads] in *.
  subst p q hp hp' rcd'. unfold answered.
  destruct Hok as (Hkind & Hci & Hcallee & Hargs & Hextra & Hlen).
  pose proof (call_entered_u ap (with_continuation (with_args ap args' aa') k2)
                id ci vars vars' conts conts' S S' rcd Hkind Hci Hcallee
                Hextra Hlen eq_refl eq_refl eq_refl eq_refl eq_refl Hargs
                (proj1 Hvars) Hst)
    as Hc.
  destruct (step (State (Apply ap) vars conts S empty_heap rcd))
    as [s1 | | ]; [ | contradiction | exact I ].
  destruct Hc
    as (cc & cc' & hv & hv' & extra & -> & Ht & Hrel & Hco & Hcbody).
  right. left. eexists. split; [ exact Ht | ].
  left. exists (code_dead ci cc ++ DK).
  split; [ exact Hcbody | split; [ exact Hrel | ] ].
  split; [ | split; [ exact Hst | repeat split ] ].
  apply code_conts_rel;
    [ exact Hco | intros _; exact Hk | apply cont_rel_with_extra; exact Hke ].
Qed.

(* Both runs within a wrapper: they apply a continuation related to the
   same values. *)
Lemma pending_answered (s t : state) :
  related_pending_v M CH CS RCH W REM CV KS DK s t -> PGP.step_rem_ok REM s ->
  answered (related_v M CH CS RCH W REM CV KS DK) eq measure s t.
Proof.
  destruct s as [p vars conts S hp rcd],
    t as [q vars' conts' S' hp' rcd'].
  intros (ac & ac' & Hp & Hq & Hk & Hc & Hargs & _ & Hst & Hhp & Hhp'
          & Hrcd) Hrem.
  cbn [state_expr state_vars state_conts state_statics state_heap
       state_reads] in *.
  subst p q hp hp' rcd'. unfold answered.
  unfold PGP.step_rem_ok in Hrem.
  cbn [state_expr state_vars state_conts state_statics] in Hrem.
  rewrite step_apply_cont.
  destruct (eval_simples vars (ac_args ac)) as [vs | ] eqn:Hvs;
    [ | exact I ].
  unfold apply_continuation.
  pose proof (cont_answered [] _ _ vs vs S S' rcd Hc (values_fit_nil _) Hst
                (Hrem vs eq_refl)) as Ha.
  destruct (apply_cont_value (resolve (ac_continuation ac) conts) vs S
              empty_heap rcd)
    as [s1 | k ws hp1 rd1 | ]; [ | | exact I ].
  - destruct Ha as (t1 & Ht1 & Hrel). right. left. exists t1.
    split; [ | exact Hrel ].
    rewrite step_apply_cont, (Hargs vs eq_refl). unfold apply_continuation.
    rewrite Hk. exact Ht1.
  - exists ws, rd1. split; [ | reflexivity ].
    rewrite step_apply_cont, (Hargs vs eq_refl). unfold apply_continuation.
    rewrite Hk. exact Ha.
Qed.

Lemma related_answered (s t : state) :
  related_v M CH CS RCH W REM CV KS DK s t -> flow_ok s ->
  PGP.step_rem_ok REM s ->
  answered (related_v M CH CS RCH W REM CV KS DK) eq measure s t.
Proof.
  intros [Hm | [Hc | Hp]] Hflow Hrem;
    [ exact (main_answered s t Hm Hflow Hrem) | exact (call_answered s t Hc)
    | exact (pending_answered s t Hp Hrem) ].
Qed.


(* [flow_ok] of every state that a state comes to, and what is left of an
   over-application calls code of [REM] only (PGP.step_rem_ok). *)
Local Abbreviation flow_run :=
  (FlambdaReaperUnboxingRefinesClosuresSimProofs.flow_run RCH REM).

(* Related terms, run on their own, refine each other, where the flow of
   the run of the first is as [RCH] says. *)
Lemma rv_refines_flow (p q : expr) :
  rv M CH CS RCH W REM CV KS DK DK p q ->
  flow_run (State p [] [] empty_static_env empty_heap no_reads) ->
  refines (State p [] [] empty_static_env empty_heap no_reads)
    (State q [] [] empty_static_env empty_heap no_reads).
Proof.
  intros Hrr Hfl.
  apply (shrinking_refines
           (fun s0 t0 =>
              related_v M CH CS RCH W REM CV KS DK s0 t0 ∧ flow_run s0)
           eq
           measure).
  - intros s0 t0 [Hr Hfl0].
    pose proof (related_answered s0 t0 Hr (proj1 (Hfl0 0 s0 eq_refl))
                  (proj2 (Hfl0 0 s0 eq_refl)))
      as Ha.
    unfold answered in Ha |- *.
    destruct (step s0) as [s1 | k vs hp rd1 | ] eqn:Hs;
      [ | exact Ha | exact I ].
    assert (Hfl1 : flow_run s1).
    { intros n s2 Hn. apply (Hfl0 (S n)). rewrite run_succ, Hs. exact Hn. }
    destruct Ha
      as [H | [(t1 & Ht & Hr1) | [(Hlt & Hr1) | (t1 & n & Ht & Hr1)]]].
    + left. exact H.
    + right. left. exists t1. exact (conj Ht (conj Hr1 Hfl1)).
    + right. right. left. exact (conj Hlt (conj Hr1 Hfl1)).
    + right. right. right. exists t1, n. exact (conj Ht (conj Hr1 Hfl1)).
  - intros vs vs' ->. reflexivity.
  - split; [ | exact Hfl ].
    left. exists DK. split; [ exact Hrr | split; [ exact env_rel_f_empty | ] ].
    split; [ intros k Hk; constructor; exact (DK_KS k Hk) | ].
    split; [ | repeat split ].
    split; [ reflexivity | split; [ reflexivity | ] ].
    intros id c Hc. discriminate Hc.
Qed.

(* Where the flow may bring any code anywhere, and what is left of an
   over-application may call any code, it is as [RCH] and [REM] say: the
   partial applications are those of the machine. *)
Lemma flow_run_total (p : expr) :
  (∀ (b : bool) (f : variable) (id : code_id), RCH b f id) ->
  (∀ id : code_id, REM id) ->
  flow_run (State p [] [] empty_static_env empty_heap no_reads).
Proof.
  intros Hall Hrall n s Hrun.
  split; [ | exact (PGP.step_rem_ok_total REM s Hrall) ].
  intros ap f v _ _ Hv. split.
  - intros cl applied aa ->.
    pose proof (PGP.pa_inv_run n _ s (PGP.pa_inv_initial p) Hrun)
      as (Hvars & _).
    exact (proj1 (proj1 (PGP.pa_ok_partial _ _ _ _)
                    (PGP.env_pa_ok_of _ _ Hvars f _ Hv))).
  - intros id slots. split; intros _; apply Hall.
Qed.

(* The same where the flow may bring any code anywhere. *)
Lemma rv_refines (p q : expr) :
  (∀ (b : bool) (f : variable) (id : code_id), RCH b f id) ->
  (∀ id : code_id, REM id) ->
  rv M CH CS RCH W REM CV KS DK DK p q ->
  refines (State p [] [] empty_static_env empty_heap no_reads)
    (State q [] [] empty_static_env empty_heap no_reads).
Proof.
  intros Hall Hrall Hrr.
  exact (rv_refines_flow p q Hrr (flow_run_total p Hall Hrall)).
Qed.

End SimulationV.

(* ======================================================================== *)
(* The relation of the rebuilds is within the relation with carriers        *)
(* ======================================================================== *)

Section Within.

Variable M : list (node * unboxed_fields).
Variable CH : variable -> option closure_repr.
Variable CS : code_id -> option code_info.
Variable RCH : bool -> variable -> code_id -> Prop.
Variable W : variable -> Prop.
Variable REM : code_id -> Prop.

Let CV0 : variable -> option (list (option closure_repr)) := fun _ => None.
Let KS0 : continuation -> list (option (list (option closure_repr))) :=
  fun _ => [].

Lemma args_fit_plain (args : list simple) :
  forallb (plain_simple M) args = true -> args_fit M CV0 [] args.
Proof.
  intros H n s Hs. destruct n; cbn [nth];
    (rewrite forallb_forall in H; apply H; exact (nth_error_In _ _ Hs)).
Qed.

Lemma params_fit_plain (ps : list variable) :
  forallb (plain_variable M) ps = true -> params_fit M CV0 [] ps.
Proof.
  intros H n p Hp. destruct n; cbn [nth];
    (rewrite forallb_forall in H; apply H; exact (nth_error_In _ _ Hp)).
Qed.

(* With no carrier, the relation of
   FlambdaReaperUnboxingRefinesClosuresSimProofs.v relates what [rv]
   relates. *)
Lemma rr_rv :
  (∀ (D : list continuation) (p q : expr),
     rr M CH CS RCH W REM D p q -> rv M CH CS RCH W REM CV0 KS0 [] D p q)
  ∧ (∀ (D : list continuation)
       (hs hs' : list (continuation * continuation_handler)),
       rr_handlers M CH CS RCH W REM D hs hs' ->
       rv_handlers M CH CS RCH W REM CV0 KS0 [] D hs hs')
  ∧ (∀ bs bs' : list static_binding,
       rr_bindings M CH CS RCH W REM bs bs' ->
       rv_bindings M CH CS RCH W REM CV0 KS0 [] bs bs').
Proof.
  apply (rr_comb M CH CS RCH W REM
    (fun D p q _ => rv M CH CS RCH W REM CV0 KS0 [] D p q)
    (fun D hs hs' _ => rv_handlers M CH CS RCH W REM CV0 KS0 [] D hs hs')
    (fun bs bs' _ => rv_bindings M CH CS RCH W REM CV0 KS0 [] bs bs'));
    intros.
  - eapply rv_let; eassumption.
  - eapply rv_plain_set; eassumption.
  - eapply rv_alloc; try eassumption; reflexivity.
  - eapply rv_alias; try eassumption; reflexivity.
  - eapply rv_load; try eassumption; reflexivity.
  - eapply rv_read; eassumption.
  - eapply rv_set; eassumption.
  - eapply rv_proj; eassumption.
  - eapply rv_proj_unboxed; try eassumption; reflexivity.
  - eapply rv_static; eassumption.
  - eapply rv_let_cont; try eassumption. apply params_fit_plain. assumption.
  - eapply rv_let_cont_rec; eassumption.
  - eapply rv_apply_cont; try eassumption. apply args_fit_plain. assumption.
  - eapply rv_switch; try eassumption. intros arm Harm.
    apply args_fit_plain.
    match goal with
    | H : forallb _ arms = true |- _ =>
      rewrite forallb_forall in H; exact (H arm Harm)
    end.
  - apply rv_invalid.
  - eapply rv_call; try eassumption; exact no_carriers_nil.
  - eapply rv_call_ind; try eassumption; exact no_carriers_nil.
  - eapply rv_call_never; try eassumption; exact no_carriers_nil.
  - eapply rv_call_never_r; try eassumption; exact no_carriers_nil.
  - eapply rv_call_never_wraps; try eassumption; exact no_carriers_nil.
  - eapply rv_let_cont_never; eassumption.
  - eapply rv_call_wraps; try eassumption; exact no_carriers_nil.
  - eapply rv_call_over; try eassumption; exact no_carriers_nil.
  - apply rv_handlers_nil.
  - eapply rv_handlers_cons; try eassumption.
    apply params_fit_plain. assumption.
  - apply rv_bindings_nil.
  - eapply rv_bindings_symbol; eassumption.
  - eapply rv_bindings_deleted; eassumption.
  - eapply rv_bindings_code; try eassumption.
    + split; [ exact no_carriers_nil | split; [ exact no_carriers_nil | ] ].
      split; [ intros p _; reflexivity | reflexivity ].
    + rewrite app_nil_r. assumption.
    + intros k _ [].
Qed.

End Within.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

(* FieldsExample of FlambdaReaperUnboxingRefinesClosuresFieldsSpec.v: the
   first rebuild and the rebuild in the mode of the fix are related by
   [rv], the blocks [x11] and [x12] and the parameter [x21] of the handler
   20 being carriers of a closure of the set of [x60] in their field 0,
   [x13] the changed name that the handler loads from [x21]. *)

Import FlambdaReaperUnboxing.Examples FieldsExample.
Local Open Scope positive_scope.

Definition r_ex : closure_repr :=
  {| cr_fields :=
       [(Field_value_slot 80,
         Unboxed [(Field_block 0 Value, Not_unboxed 81);
                  (Field_block 1 Value, Not_unboxed 82)])];
     cr_function_slots := [(70, 83)];
     cr_current := 70 |}.

Definition first1 : expr :=
  Let_static
    [Bind_code 54
       (Code [40] 41 3 4 metadata1
          (Let 45 Value (Project_value_slot_from 70 80 (Var 41))
             (Let 46 Value (load 0 (Var 45))
                (Let 47 Value (load 1 (Var 45))
                   (Let 48 Value (add (Var 46) (Var 47))
                      (Let 49 Value (add (Var 48) (Var 40))
                         (return_to 3 [Var 49])))))))]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
          (Let_cont_non_recursive 20
             (Handler [21] (make_handler_metadata [Value])
                (Let 13 Value (load 0 (Var 21)) (Apply (call arity1))))
             (Let 11 Value (make_block [Var 60])
                (Let 12 Value (make_block [Var 60; Const (Poison Value)])
                   (Switch (Const (Naked_immediate 0))
                      [(0%Z, to 20 [Var 11]); (1%Z, to 20 [Var 12])])))))).

Lemma first1_eq :
  first_rebuild Auto interface unit_expr tables [] true = first1.
Proof. vm_compute. reflexivity. Qed.

Definition f10 : unboxed_fields :=
  [(Field_block 0 Value, Not_unboxed 63);
   (Field_block 1 Value, Not_unboxed 64)].
Definition f45 : unboxed_fields :=
  [(Field_block 0 Value, Not_unboxed 61);
   (Field_block 1 Value, Not_unboxed 62)].
Definition nested80 : unboxed_fields :=
  [(Field_block 0 Value, Not_unboxed 81);
   (Field_block 1 Value, Not_unboxed 82)].

Definition M_ex : list (node * unboxed_fields) :=
  [(Node_variable 10, f10); (Node_variable 45, f45); (Node_variable 41, []);
   (Node_variable 60, []); (Node_variable 13, []); (Node_variable 11, []);
   (Node_variable 12, []); (Node_variable 21, [])].

Definition CH_ex (x : variable) : option closure_repr :=
  if (x =? 41) || (x =? 60) || (x =? 13) then Some r_ex else None.

Definition CV_ex (x : variable) : option (list (option closure_repr)) :=
  if x =? 11 then Some [Some r_ex]
  else if x =? 12 then Some [Some r_ex; None]
  else if x =? 21 then Some [Some r_ex]
  else None.

Definition KS_ex (k : continuation)
    : list (option (list (option closure_repr))) :=
  if k =? 20 then [Some [Some r_ex]] else [].

Definition ci54 : code_info :=
  Code_info (Some r_ex) 1 false [CSP.Psh_plain] arity1.

Definition CS_ex (id : code_id) : option code_info :=
  if id =? 54 then Some ci54 else None.

Lemma ex_M_distinct : distinct (field_variables M_ex) = true.
Proof. vm_compute. reflexivity. Qed.

Lemma ex_CH_M (x : variable) (r : closure_repr) :
  CH_ex x = Some r -> fields_of M_ex x = Some [].
Proof.
  unfold CH_ex. destruct (Pos.eqb_spec x 41) as [-> | _];
    [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 60) as [-> | _]; [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 13) as [-> | _]; [ intros _; reflexivity | ].
  discriminate.
Qed.

Lemma ex_CH_fresh (x : variable) (r : closure_repr) :
  CH_ex x = Some r -> among x (field_variables M_ex) = false.
Proof.
  unfold CH_ex. destruct (Pos.eqb_spec x 41) as [-> | _];
    [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 60) as [-> | _]; [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 13) as [-> | _]; [ intros _; reflexivity | ].
  discriminate.
Qed.

Lemma ex_CV_M (x : variable) (shs : list (option closure_repr)) :
  CV_ex x = Some shs -> fields_of M_ex x = Some [].
Proof.
  unfold CV_ex. destruct (Pos.eqb_spec x 11) as [-> | _];
    [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 12) as [-> | _]; [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 21) as [-> | _]; [ intros _; reflexivity | ].
  discriminate.
Qed.

Lemma ex_CV_fresh (x : variable) (shs : list (option closure_repr)) :
  CV_ex x = Some shs -> among x (field_variables M_ex) = false.
Proof.
  unfold CV_ex. destruct (Pos.eqb_spec x 11) as [-> | _];
    [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 12) as [-> | _]; [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 21) as [-> | _]; [ intros _; reflexivity | ].
  discriminate.
Qed.

Lemma ex_CV_CH (x : variable) (shs : list (option closure_repr)) :
  CV_ex x = Some shs -> CH_ex x = None.
Proof.
  unfold CV_ex. destruct (Pos.eqb_spec x 11) as [-> | _];
    [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 12) as [-> | _]; [ intros _; reflexivity | ].
  destruct (Pos.eqb_spec x 21) as [-> | _]; [ intros _; reflexivity | ].
  discriminate.
Qed.

Lemma ex_DK_KS (k : continuation) : ~ In k [20] -> no_carriers (KS_ex k).
Proof.
  intros Hk. unfold KS_ex. destruct (Pos.eqb_spec k 20) as [-> | _].
  - exfalso. apply Hk. left. reflexivity.
  - exact no_carriers_nil.
Qed.

Section Example.
Let rv_ex := rv M_ex CH_ex CS_ex (fun _ _ _ => True) (fun _ => False)
  (fun _ => True) CV_ex KS_ex [20].

Lemma ex_shapes_eq : shapes_eq [Some r_ex; None] [Some r_ex].
Proof.
  intros [ | [ | n]]; [ reflexivity | reflexivity | destruct n; reflexivity ].
Qed.

Lemma ex_body :
  rv_ex [20]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
          (Let_cont_non_recursive 20
             (Handler [21] (make_handler_metadata [Value])
                (Let 13 Value (load 0 (Var 21)) (Apply (call arity1))))
             (Let 11 Value (make_block [Var 60])
                (Let 12 Value (make_block [Var 60; Const (Poison Value)])
                   (Switch (Const (Naked_immediate 0))
                      [(0%Z, to 20 [Var 11]); (1%Z, to 20 [Var 12])]))))))
    (Let 64 Value (Simple (int 8))
       (Let 63 Value (Simple (int 7))
          (Let 60 Value
             (Closure_of_set 83 [(83, 54)] [(81, Var 63); (82, Var 64)])
             (Let_cont_non_recursive 20
                (Handler [21] (make_handler_metadata [Value])
                   (Let 13 Value (load 0 (Var 21)) (Apply (call arity1))))
                (Let 11 Value (make_block [Var 60])
                   (Let 12 Value (make_block [Var 60; Const (Poison Value)])
                      (Switch (Const (Naked_immediate 0))
                         [(0%Z, to 20 [Var 11]); (1%Z, to 20 [Var 12])]))))))).
Proof.
  refine (rv_alloc M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 10
            (make_block [int 7; int 8]) f10
            [[(63, Value, int 7)]; [(64, Value, int 8)]] _ _ eq_refl eq_refl
            eq_refl eq_refl _ _ _).
  - constructor.
    + exists Value, (int 7). split; [ reflexivity | ].
      split; [ exists 0%nat; repeat split | reflexivity ].
    + constructor; [ | constructor ].
      exists Value, (int 8). split; [ reflexivity | ].
      split; [ exists 1%nat; repeat split | reflexivity ].
  - intros q args H. discriminate H.
  - refine (rv_set M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 60 r_ex
              [(70, 54)] [(80, Var 10)] _ _
              eq_refl eq_refl _ _ _).
    + constructor; [ | constructor ].
      exists (Var 10). split; [ reflexivity | ].
      exists 10, f10. eexists.
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; reflexivity.
    + vm_compute. repeat constructor; cbn; intuition discriminate.
    + apply rv_let_cont.
      * intros [ | n] p Hp; [ | destruct n; discriminate Hp ].
        injection Hp as <-. exists [Some r_ex].
        split; [ reflexivity | intros n; reflexivity ].
      * refine (rv_load_held M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 13
                  Value _ Immutable 0 21
                  [Some r_ex] _ _ eq_refl eq_refl _).
        refine (rv_call M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _
                  (call arity1) 54 ci54 [int 32]
                  arity1 eq_refl eq_refl _ _ eq_refl eq_refl _ _ _ _).
        -- exists 13. split; reflexivity.
        -- repeat split.
        -- intros [ H | [] ]. discriminate H.
        -- intros [ H | [] ]. discriminate H.
        -- exact no_carriers_nil.
        -- exact no_carriers_nil.
      * cbn [without filter negb among].
        refine (rv_block M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 11 Value 0
                  [Var 60] [Some r_ex]
                  _ _ eq_refl _ _).
        -- intros [ | n] s Hs; [ | destruct n; discriminate Hs ].
           injection Hs as <-. exists 60. split; reflexivity.
        -- refine (rv_block M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 12 Value 0
                     [Var 60; Const (Poison Value)] [Some r_ex; None] _ _
                     eq_refl _ _).
           ++ intros [ | [ | n]] s Hs; [ | | destruct n; discriminate Hs ].
              ** injection Hs as <-. exists 60. split; reflexivity.
              ** injection Hs as <-. reflexivity.
           ++ apply rv_switch; [ reflexivity | | ].
              ** intros arm [<- | [<- | []]]; intros [ | n] s Hs;
                   try (destruct n; discriminate Hs); injection Hs as <-.
                 --- exists 11, [Some r_ex].
                     split; [ reflexivity | split; [ reflexivity | ] ].
                     intros n; reflexivity.
                 --- exists 12, [Some r_ex; None].
                     split; [ reflexivity | split; [ reflexivity | ] ].
                     exact ex_shapes_eq.
              ** intros arm _ [].
Qed.

Lemma ex_code_body :
  rv_ex [20]
    (Let 45 Value (Project_value_slot_from 70 80 (Var 41))
       (Let 46 Value (load 0 (Var 45))
          (Let 47 Value (load 1 (Var 45))
             (Let 48 Value (add (Var 46) (Var 47))
                (Let 49 Value (add (Var 48) (Var 40))
                   (return_to 3 [Var 49]))))))
    (Let 62 Value (Project_value_slot_from 83 82 (Var 41))
       (Let 61 Value (Project_value_slot_from 83 81 (Var 41))
          (Let 46 Value (Simple (Var 61))
             (Let 47 Value (Simple (Var 62))
                (Let 48 Value (add (Var 46) (Var 47))
                   (Let 49 Value (add (Var 48) (Var 40))
                      (return_to 3 [Var 49]))))))).
Proof.
  refine (rv_proj_unboxed M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 45
            (Project_value_slot_from 70 80 (Var 41)) 80 (Var 41) 41 r_ex f45
            nested80 [(61, 81, Value); (62, 82, Value)] _ _ eq_refl eq_refl
            eq_refl eq_refl eq_refl (or_introl eq_refl) eq_refl
            (or_introl eq_refl) eq_refl _).
  refine (rv_read M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 46 Value
            (load 0 (Var 45))
            (Field_block 0 Value) (Var 45) 45 61 f45 _ _ eq_refl eq_refl
            (or_introl eq_refl) eq_refl (or_introl eq_refl) _).
  refine (rv_read M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 47 Value
            (load 1 (Var 45))
            (Field_block 1 Value) (Var 45) 45 62 f45 _ _ eq_refl eq_refl
            (or_introl eq_refl) eq_refl (or_intror (or_introl eq_refl)) _).
  refine (rv_let M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 48 Value
            (add (Var 46) (Var 47)) _ _ eq_refl eq_refl _ _);
    [ intros q args H; discriminate H | ].
  refine (rv_let M_ex CH_ex CS_ex _ _ _ CV_ex KS_ex [20] _ 49 Value
            (add (Var 48) (Var 40)) _ _ eq_refl eq_refl _ _);
    [ intros q args H; discriminate H | ].
  apply rv_apply_cont.
  - intros [ | n] s Hs; [ | destruct n; discriminate Hs ].
    injection Hs as <-. reflexivity.
  - intros [ H | [] ]. discriminate H.
Qed.

Lemma ex_unit : rv_ex [20] first1 rebuilt.
Proof.
  apply rv_static; [ | exact ex_body ].
  eapply rv_bindings_code with (ci := ci54); [ | | | | apply rv_bindings_nil ].
  - unfold code_frame. split; [ reflexivity | ].
    split; [ unfold params_frame; cbn; repeat split | ].
    repeat split.
  - split; [ exact no_carriers_nil | split; [ exact no_carriers_nil | ] ].
    split; [ intros p [<- | []]; reflexivity | reflexivity ].
  - exact ex_code_body.
  - intros k Hk [<- | []]. cbn in Hk. intuition discriminate.
Qed.
End Example.

(* The first rebuild and the rebuild of FieldsExample, related by [rv]:
   the rebuilt unit refines the first rebuild by the simulation. *)
Lemma fields_example_rv :
  program_refines (first_rebuild Auto interface unit_expr tables [] true)
    rebuilt.
Proof.
  rewrite first1_eq.
  exact (rv_refines M_ex ex_M_distinct CH_ex ex_CH_M ex_CH_fresh CS_ex _ _ _
           CV_ex ex_CV_M ex_CV_fresh ex_CV_CH KS_ex [20] ex_DK_KS first1
           rebuilt (fun _ _ _ => I) (fun _ => I) ex_unit).
Qed.
