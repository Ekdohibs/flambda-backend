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

(* The call witnesses of the traversal with [Auto]: the invariant [winv]
   of the widgets of FlambdaReaperLeastProofs.v (module [AutoWidgets]),
   with the nodes read for their code id (the call witnesses) as well. The
   traversal makes each call witness fresh, gives it its arguments, reads
   its code id into a node with any usage, and puts something into it only
   by an alias (or a propagate) from the widget of the call, or, for the
   witnesses of a call of unknown arity after the first, by a read off a
   node with the field of unknown arity. The steps other than the calls
   put nothing into a call witness ([good] excludes them), read no code id
   and give no argument ([no_mark]). [witness_of_traversal]: an argument
   fact whose call witness is an alias of the read of a node with the
   field of known arity meets [witness_only_from] and [witness_called] of
   FlambdaReaperUnboxingRefinesWithin13Spec.v. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperSolutionSpec
  FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperCallingConventionsSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec
  FlambdaReaperUnboxingRefinesWithin13Spec.
From OxCamlFlambda2 Require FlambdaMapProofs FlambdaReaperFlowProofs.
Import ListNotations.



(* The node that a call of known arity reads off its callee (its widget)
   is made by the call, and with [Auto] the delayed facts of the call go
   to two other nodes that the call makes ([add_apply]). The invariant
   of the accumulator ([winv]): the widgets are made nodes, and nothing
   puts anything into one but its read and an alias that holds where its
   callee has any source; the nodes that facts put something into are
   made before the counter; and the nodes of the deps into which the
   delayed facts put something are not widgets ([good]). A step adds
   facts that put something only into nodes that are not made, good at
   the start of the step or made by it ([ext]); the call of known arity
   is the one step that makes a widget ([tstep_call_kind]). *)
Module AutoWitnesses.

Abbreviation known := (Field_call_witness Known_arity_code_pointer).
Abbreviation unknown := (Field_call_witness Unknown_arity_code_pointer).
Abbreviation cid := Field_code_id_of_call_witness.
Abbreviation env_conts := FlambdaReaperTraversal.env_conts.

(* The nodes that a fact puts where [only_read_into] looks. *)
Definition into_nodes (fct : fact) : list node :=
  match fct with
  | Fact_alias to_ _ | Fact_use to_ _ | Fact_propagate _ to_ _
  | Fact_alias_if_any_source _ to_ _ | Fact_accessor to_ _ _ => [to_]
  | Fact_parameter base _ to_ => [base; to_]
  | Fact_constructor base _ _ => [base]
  | Fact_any_source x | Fact_any_source_if_used _ x => [x]
  | Fact_argument _ _ _ | Fact_any_usage _ => []
  end.

(* What [only_read_into] lets a fact do to a widget read off [n]. *)
Definition widget_fact_ok (fct : fact) (n : node) : Prop :=
  match fct with
  | Fact_accessor _ f base => f = known ∧ base = n
  | Fact_alias_if_any_source c _ _ => c = n
  | _ => False
  end.

Definition made_lt (x : node) (p : positive) : Prop :=
  ∀ k, x = Node_made k -> (k < p)%positive.

(* [x] is read off a node with the field of known arity (a widget), or
   is read for its code id (a call witness). *)
Definition widget (a : acc) (x : node) : Prop :=
  (∃ n, Fact_accessor x known n ∈ acc_facts a)
  ∨ (∃ c, Fact_accessor c cid x ∈ acc_facts a).

(* What a fact may do to a call witness: alias it from [s] (an alias or a
   propagate), or, with [None], read it off a node with the field of
   unknown arity. *)
Definition into_kind (fct : fact) (w : node) (k : option node) : Prop :=
  match k with
  | Some s => fct = Fact_alias w s ∨ ∃ i, fct = Fact_propagate i w s
  | None => ∃ v, fct = Fact_accessor w unknown v
  end.

(* The facts that only a call adds. *)
Definition no_mark (fct : fact) : Prop :=
  match fct with
  | Fact_accessor _ f _ => f <> known ∧ f <> cid
  | Fact_argument _ _ _ => False
  | _ => True
  end.

(* [x] is made before [a] and is not a widget of it. *)
Definition good (a : acc) (x : node) : Prop :=
  made_lt x (acc_next a) ∧ ~ widget a x.

Definition not_made (x : node) : Prop := ∀ k, x <> Node_made k.

(* [x] is not made, or good in [a0], or made from [a0] to [a]. *)
Definition ok_node (a0 a : acc) (x : node) : Prop :=
  not_made x ∨ good a0 x
  ∨ ∃ k, x = Node_made k ∧ (acc_next a0 <= k)%positive
         ∧ (k < acc_next a)%positive.

(* The nodes of a code dep that facts put something into. *)
Definition code_dep_nodes (cd : code_dep) : list node :=
  cd_my_closure cd :: cd_exn cd :: cd_return cd.

Record winv (a : acc) : Prop := {
  wi_into : ∀ fct x,
    fct ∈ acc_facts a -> x ∈ into_nodes fct -> made_lt x (acc_next a);
  wi_made : ∀ w, widget a w -> ∃ k, w = Node_made k;
  wi_widget : ∀ w n fct,
    Fact_accessor w known n ∈ acc_facts a -> fct ∈ acc_facts a ->
    w ∈ into_nodes fct -> widget_fact_ok fct n;
  wi_code_deps : ∀ id cd x,
    (id, cd) ∈ acc_code_deps a -> x ∈ code_dep_nodes cd -> good a x;
  wi_apply_deps : ∀ d,
    d ∈ acc_apply_deps a -> good a (ad_apply_call_witness d);
  wi_closure_deps : ∀ d,
    d ∈ acc_closure_deps a -> good a (cld_let_bound_name_of_the_closure d);
  wi_lt : ∀ w, widget a w -> made_lt w (acc_next a);
  wi_called : ∀ c w,
    Fact_accessor c cid w ∈ acc_facts a -> Fact_any_usage c ∈ acc_facts a;
  wi_args : ∀ f i w,
    Fact_argument f i w ∈ acc_facts a ->
    ∃ c, Fact_accessor c cid w ∈ acc_facts a;
  wi_witness : ∀ c w,
    Fact_accessor c cid w ∈ acc_facts a ->
    ∃ k, ∀ fct, fct ∈ acc_facts a -> w ∈ into_nodes fct -> into_kind fct w k
}.

Definition env_good (env : traverse_env) (a : acc) : Prop :=
  ∀ k params x, (k, params) ∈ env_conts env -> x ∈ params -> good a x.

(* The widgets of [a'] are those of [a] and nodes made from [a]. *)
Definition grows (a a' : acc) : Prop :=
  (acc_next a <= acc_next a')%positive
  ∧ ∀ w, widget a' w ->
      widget a w ∨ ∃ k, w = Node_made k ∧ (acc_next a <= k)%positive.

(* From [a] to [a'], facts are added that put something into nodes that
   are not made, good in [a0] or made from [a0], and no widget; and deps
   of such nodes. *)
Record ext (a0 a a' : acc) : Prop := {
  ext_next : (acc_next a <= acc_next a')%positive;
  ext_facts : ∃ L, acc_facts a' = L ++ acc_facts a
    ∧ (∀ fct x, fct ∈ L -> x ∈ into_nodes fct -> ok_node a0 a' x)
    ∧ (∀ fct, fct ∈ L -> no_mark fct);
  ext_code_deps : ∀ id cd, (id, cd) ∈ acc_code_deps a' ->
    (id, cd) ∈ acc_code_deps a
    ∨ ∀ x, x ∈ code_dep_nodes cd -> ok_node a0 a' x;
  ext_apply_deps : ∀ d, d ∈ acc_apply_deps a' ->
    d ∈ acc_apply_deps a ∨ ok_node a0 a' (ad_apply_call_witness d);
  ext_closure_deps : ∀ d, d ∈ acc_closure_deps a' ->
    d ∈ acc_closure_deps a
    ∨ ok_node a0 a' (cld_let_bound_name_of_the_closure d)
}.

(* ------------------------------------------------------------------------ *)
(* Basic lemmas                                                             *)
(* ------------------------------------------------------------------------ *)

Lemma made_lt_mono (x : node) (p q : positive) :
  made_lt x p -> (p <= q)%positive -> made_lt x q.
Proof. intros H Hle k Hk. specialize (H k Hk). lia. Qed.

Lemma not_made_simple (s : simple) : not_made (node_of_simple s).
Proof. intros k. destruct s; discriminate. Qed.

Lemma ok_node_mono (a0 a a' : acc) (x : node) :
  (acc_next a <= acc_next a')%positive -> ok_node a0 a x -> ok_node a0 a' x.
Proof.
  intros Hle [H | [H | (k & -> & H1 & H2)]]; [ left | right; left | ];
    auto.
  right; right. exists k. split; [ reflexivity | lia ].
Qed.

Lemma ok_simple (a0 a : acc) (s : simple) : ok_node a0 a (node_of_simple s).
Proof. left. apply not_made_simple. Qed.

Lemma ok_not_made (a0 a : acc) (x : node) : not_made x -> ok_node a0 a x.
Proof. intros H. left. exact H. Qed.

Lemma ok_good (a0 a : acc) (x : node) : good a0 x -> ok_node a0 a x.
Proof. intros H. right; left. exact H. Qed.

Lemma ok_made (a0 a : acc) (k : positive) :
  (acc_next a0 <= k)%positive -> (k < acc_next a)%positive ->
  ok_node a0 a (Node_made k).
Proof. intros H1 H2. right; right. exists k. auto. Qed.

Lemma ext_trans (a0 a a1 a2 : acc) :
  ext a0 a a1 -> ext a0 a1 a2 -> ext a0 a a2.
Proof.
  intros [Hn1 (L1 & Hf1 & Hi1 & Hw1) Hc1 Hap1 Hcl1]
    [Hn2 (L2 & Hf2 & Hi2 & Hw2) Hc2 Hap2 Hcl2].
  constructor; [ lia | | | | ].
  - exists (L2 ++ L1). split; [ rewrite Hf2, Hf1, app_assoc; reflexivity | ].
    split.
    + intros fct x Hin Hx. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hi2 _ _ Hin Hx) | ].
      exact (ok_node_mono _ _ _ _ Hn2 (Hi1 _ _ Hin Hx)).
    + intros fct Hin. apply in_app_or in Hin as [Hin | Hin];
        [ exact (Hw2 _ Hin) | exact (Hw1 _ Hin) ].
  - intros id cd Hin. destruct (Hc2 _ _ Hin) as [Hin' | H]; [ | right; auto ].
    destruct (Hc1 _ _ Hin') as [H' | H']; [ left; auto | right ].
    intros x Hx. exact (ok_node_mono _ _ _ _ Hn2 (H' x Hx)).
  - intros d Hin. destruct (Hap2 _ Hin) as [Hin' | H]; [ | right; auto ].
    destruct (Hap1 _ Hin') as [H' | H']; [ left; auto | right ].
    exact (ok_node_mono _ _ _ _ Hn2 H').
  - intros d Hin. destruct (Hcl2 _ Hin) as [Hin' | H]; [ | right; auto ].
    destruct (Hcl1 _ Hin') as [H' | H']; [ left; auto | right ].
    exact (ok_node_mono _ _ _ _ Hn2 H').
Qed.

Lemma ext_same (a0 a a' : acc) :
  (acc_next a <= acc_next a')%positive ->
  acc_facts a' = acc_facts a -> acc_code_deps a' = acc_code_deps a ->
  acc_apply_deps a' = acc_apply_deps a ->
  acc_closure_deps a' = acc_closure_deps a -> ext a0 a a'.
Proof.
  intros Hn Hf Hc Hap Hcl. constructor; auto.
  - exists []. rewrite Hf. split; [ reflexivity | split ];
      [ intros fct x [] | intros ? [] ].
  - intros id cd Hin. left. rewrite <- Hc. exact Hin.
  - intros d Hin. left. rewrite <- Hap. exact Hin.
  - intros d Hin. left. rewrite <- Hcl. exact Hin.
Qed.

Lemma ext_refl (a0 a : acc) : ext a0 a a.
Proof. apply ext_same; (reflexivity || lia). Qed.

Lemma ext_add_facts (a0 a : acc) (L : list fact) :
  (∀ fct x, fct ∈ L -> x ∈ into_nodes fct -> ok_node a0 a x) ->
  (∀ fct, fct ∈ L -> no_mark fct) ->
  ext a0 a (add_facts L a).
Proof.
  intros Hi Hw. constructor; cbn [acc_next acc_facts acc_code_deps
    acc_apply_deps acc_closure_deps add_facts]; [ lia | | | | ].
  - exists L. split; [ reflexivity | split; assumption ].
  - intros id cd Hin. left. exact Hin.
  - intros d Hin. left. exact Hin.
  - intros d Hin. left. exact Hin.
Qed.

Lemma ext_add_fact (a0 a : acc) (fct : fact) :
  (∀ x, x ∈ into_nodes fct -> ok_node a0 a x) ->
  no_mark fct ->
  ext a0 a (add_fact fct a).
Proof.
  intros Hi Hw. apply ext_add_facts.
  - intros fct' x [<- | []] Hx. exact (Hi x Hx).
  - intros fct' [<- | []]. exact Hw.
Qed.

Lemma ext_fresh (a0 a : acc) : ext a0 a (snd (fresh a)).
Proof. apply ext_same; cbn; (reflexivity || lia). Qed.

Lemma fresh_fst (a : acc) : fst (fresh a) = Node_made (acc_next a).
Proof. reflexivity. Qed.

Lemma fresh_next (a : acc) :
  acc_next (snd (fresh a)) = Pos.succ (acc_next a).
Proof. reflexivity. Qed.

Lemma ok_fresh (a0 a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  ok_node a0 (snd (fresh a)) (fst (fresh a)).
Proof. intros H. apply ok_made; cbn; lia. Qed.

Lemma ext_note_simple (a0 : acc) (s : simple) (a : acc) :
  ext a0 a (note_simple s a).
Proof. destruct s; apply ext_same; cbn; (reflexivity || lia). Qed.

Lemma note_simples_fields (l : list simple) (a : acc) :
  acc_next (note_simples l a) = acc_next a
  ∧ acc_facts (note_simples l a) = acc_facts a
  ∧ acc_code_deps (note_simples l a) = acc_code_deps a
  ∧ acc_apply_deps (note_simples l a) = acc_apply_deps a
  ∧ acc_closure_deps (note_simples l a) = acc_closure_deps a.
Proof.
  unfold note_simples. revert a. induction l as [ | s l IH]; intros a;
    [ auto | ].
  cbn -[note_simple].
  destruct (IH (note_simple s a)) as (H1 & H2 & H3 & H4 & H5).
  rewrite H1, H2, H3, H4, H5. destruct s; cbn; auto.
Qed.

Lemma ext_note_simples (a0 : acc) (l : list simple) (a : acc) :
  ext a0 a (note_simples l a).
Proof.
  destruct (note_simples_fields l a) as (H1 & H2 & H3 & H4 & H5).
  apply ext_same; auto. rewrite H1. lia.
Qed.

Lemma ext_push_apply_dep (a0 : acc) (d : apply_dep) (a : acc) :
  ok_node a0 a (ad_apply_call_witness d) -> ext a0 a (push_apply_dep d a).
Proof.
  intros H. constructor; cbn; [ lia | | | | ].
  - exists []. split; [ reflexivity | split ];
      [ intros fct x [] | intros ? [] ].
  - intros id cd Hin. left. exact Hin.
  - intros d' [<- | Hin]; [ right; exact H | left; exact Hin ].
  - intros d' Hin. left. exact Hin.
Qed.

Lemma ext_push_closure_dep (a0 : acc) (d : closure_dep) (a : acc) :
  ok_node a0 a (cld_let_bound_name_of_the_closure d) ->
  ext a0 a (push_closure_dep d a).
Proof.
  intros H. constructor; cbn; [ lia | | | | ].
  - exists []. split; [ reflexivity | split ];
      [ intros fct x [] | intros ? [] ].
  - intros id cd Hin. left. exact Hin.
  - intros d' Hin. left. exact Hin.
  - intros d' [<- | Hin]; [ right; exact H | left; exact Hin ].
Qed.

Lemma ext_add_code_dep (a0 : acc) (id : code_id) (cd : code_dep)
    (a : acc) :
  (∀ x, x ∈ code_dep_nodes cd -> ok_node a0 a x) ->
  ext a0 a (add_code_dep id cd a).
Proof.
  intros H. constructor; cbn; [ lia | | | | ].
  - exists []. split; [ reflexivity | split ];
      [ intros fct x [] | intros ? [] ].
  - intros id' cd' [Heq | Hin]; [ injection Heq as <- <-; right; exact H
                                | left; exact Hin ].
  - intros d' Hin. left. exact Hin.
  - intros d' Hin. left. exact Hin.
Qed.

Lemma ext_fold {A : Type} (a0 : acc) (f : acc -> A -> acc) (l : list A)
    (a : acc) :
  (∀ y b, y ∈ l -> (acc_next a <= acc_next b)%positive -> ext a0 b (f b y)) ->
  ext a0 a (List.fold_left f l a).
Proof.
  revert a. induction l as [ | y l IH]; intros a H; cbn [List.fold_left].
  - apply ext_refl.
  - pose proof (H y a (or_introl eq_refl) (Pos.le_refl _)) as H1.
    apply (ext_trans _ _ _ _ H1). apply IH.
    intros y' b Hy' Hb. apply H; [ right; exact Hy' | ].
    pose proof (ext_next _ _ _ H1). lia.
Qed.

(* What [ext] gives where [a0] is the invariant. *)
Lemma widget_lt (a : acc) (w : node) :
  winv a -> widget a w -> made_lt w (acc_next a).
Proof. intros Hinv H. exact (wi_lt a Hinv w H). Qed.

(* The widgets of [a'], whose facts are those of [a] and facts that only a
   call adds, are those of [a]. *)
Lemma widget_app (L : list fact) (a a' : acc) (w : node) :
  acc_facts a' = L ++ acc_facts a -> (∀ fct, fct ∈ L -> no_mark fct) ->
  widget a' w -> widget a w.
Proof.
  intros Hf Hw [[n Hin] | [c Hin]]; rewrite Hf in Hin;
    apply in_app_or in Hin as [Hin | Hin].
  - destruct (Hw _ Hin) as [H _]. destruct (H eq_refl).
  - left. exists n. exact Hin.
  - destruct (Hw _ Hin) as [_ H]. destruct (H eq_refl).
  - right. exists c. exact Hin.
Qed.

Lemma ok_close (a0 a' : acc) (x : node) :
  winv a0 -> ext a0 a0 a' -> ok_node a0 a' x -> good a' x.
Proof.
  intros Hinv [Hn (L & Hf & Hi & Hw) Hc Hap Hcl].
  assert (Hwid : ∀ w, widget a' w -> widget a0 w)
    by (intros w; exact (widget_app L a0 a' w Hf Hw)).
  intros [Hx | [[Hlt Hnw] | (k & -> & H1 & H2)]].
  - split; [ intros k -> ; destruct (Hx k eq_refl) | ].
    intros Hwx. destruct (wi_made a0 Hinv x (Hwid x Hwx)) as [k ->].
    exact (Hx k eq_refl).
  - split; [ intros k Hk; specialize (Hlt k Hk); lia | ].
    intros Hwx. exact (Hnw (Hwid x Hwx)).
  - split; [ intros k' Hk; injection Hk as <-; exact H2 | ].
    intros Hwx. specialize (widget_lt a0 _ Hinv (Hwid _ Hwx) k eq_refl).
    lia.
Qed.

Lemma ext_close (a0 a' : acc) :
  winv a0 -> ext a0 a0 a' -> winv a' ∧ grows a0 a'.
Proof.
  intros Hinv [Hn (L & Hf & Hi & Hw) Hc Hap Hcl].
  assert (Hwid : ∀ w, widget a' w -> widget a0 w)
    by (intros w; exact (widget_app L a0 a' w Hf Hw)).
  assert (Hgood : ∀ x, ok_node a0 a' x -> good a' x).
  { intros x [Hx | [[Hlt Hnw] | (k & -> & H1 & H2)]].
    - split; [ intros k -> ; destruct (Hx k eq_refl) | ].
      intros Hwx. destruct (wi_made a0 Hinv x (Hwid x Hwx)) as [k ->].
      exact (Hx k eq_refl).
    - split; [ intros k Hk; specialize (Hlt k Hk); lia | ].
      intros Hwx. exact (Hnw (Hwid x Hwx)).
    - split; [ intros k' Hk; injection Hk as <-; exact H2 | ].
      intros Hwx. specialize (widget_lt a0 _ Hinv (Hwid _ Hwx) k eq_refl).
      lia. }
  assert (Hgood0 : ∀ x, good a0 x -> good a' x).
  { intros x Hx. apply Hgood. right; left. exact Hx. }
  split; [ constructor | split; [ exact Hn | ] ].
  - intros fct x Hin Hx. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin].
    + exact (proj1 (Hgood x (Hi _ _ Hin Hx))).
    + intros k Hk. specialize (wi_into a0 Hinv _ _ Hin Hx k Hk). lia.
  - intros w Hwx. exact (wi_made a0 Hinv w (Hwid w Hwx)).
  - intros w n fct Hw' Hfct Hx. rewrite Hf in Hw', Hfct.
    apply in_app_or in Hw' as [Hw' | Hw'];
      [ destruct (Hw _ Hw') as [H _]; destruct (H eq_refl) | ].
    apply in_app_or in Hfct as [Hfct | Hfct].
    + exfalso. destruct (Hgood w (Hi _ _ Hfct Hx)) as [_ Hnw].
      apply Hnw. left. exists n. rewrite Hf. apply in_or_app. right.
      exact Hw'.
    + exact (wi_widget a0 Hinv w n fct Hw' Hfct Hx).
  - intros id cd x Hin Hx. destruct (Hc _ _ Hin) as [Hin' | H].
    + exact (Hgood0 _ (wi_code_deps a0 Hinv _ _ _ Hin' Hx)).
    + exact (Hgood _ (H x Hx)).
  - intros d Hin. destruct (Hap _ Hin) as [Hin' | H].
    + exact (Hgood0 _ (wi_apply_deps a0 Hinv _ Hin')).
    + exact (Hgood _ H).
  - intros d Hin. destruct (Hcl _ Hin) as [Hin' | H].
    + exact (Hgood0 _ (wi_closure_deps a0 Hinv _ Hin')).
    + exact (Hgood _ H).
  - intros w Hwx. exact (made_lt_mono _ _ _ (wi_lt a0 Hinv w (Hwid w Hwx)) Hn).
  - intros c w Hin. rewrite Hf in Hin |- *.
    apply in_app_or in Hin as [Hin | Hin];
      [ destruct (Hw _ Hin) as [_ H]; destruct (H eq_refl) | ].
    apply in_or_app. right. exact (wi_called a0 Hinv _ _ Hin).
  - intros f i w Hin. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin]; [ destruct (Hw _ Hin) | ].
    destruct (wi_args a0 Hinv _ _ _ Hin) as [c Hc']. exists c. rewrite Hf.
    apply in_or_app. right. exact Hc'.
  - intros c w Hin. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin];
      [ destruct (Hw _ Hin) as [_ H]; destruct (H eq_refl) | ].
    destruct (wi_witness a0 Hinv _ _ Hin) as [k Hk]. exists k.
    intros fct Hfct Hx. rewrite Hf in Hfct.
    apply in_app_or in Hfct as [Hfct | Hfct]; [ | exact (Hk _ Hfct Hx) ].
    exfalso. destruct (Hgood w (Hi _ _ Hfct Hx)) as [_ Hnw]. apply Hnw.
    right. exists c. rewrite Hf. apply in_or_app. right. exact Hin.
  - intros w Hwx. left. exact (Hwid w Hwx).
Qed.

Lemma grows_refl (a : acc) : grows a a.
Proof. split; [ lia | intros w H; left; exact H ]. Qed.

Lemma grows_trans (a a1 a2 : acc) : grows a a1 -> grows a1 a2 -> grows a a2.
Proof.
  intros [Hn1 Hw1] [Hn2 Hw2]. split; [ lia | ].
  intros w Hw. destruct (Hw2 w Hw) as [H | (k & -> & Hk)].
  - destruct (Hw1 _ H) as [H' | (k & -> & Hk)]; [ left; exact H' | ].
    right. exists k. split; [ reflexivity | lia ].
  - right. exists k. split; [ reflexivity | lia ].
Qed.

Lemma good_grows (a a' : acc) (x : node) :
  grows a a' -> good a x -> good a' x.
Proof.
  intros [Hn Hw] [Hlt Hnw]. split.
  - intros k Hk. specialize (Hlt k Hk). lia.
  - intros Hwx. destruct (Hw x Hwx) as [H | (k & -> & Hk)];
      [ exact (Hnw H) | ].
    specialize (Hlt k eq_refl). lia.
Qed.

Lemma env_good_grows (env : traverse_env) (a a' : acc) :
  grows a a' -> env_good env a -> env_good env a'.
Proof.
  intros Hg H k params x Hin Hx. exact (good_grows _ _ _ Hg (H _ _ _ Hin Hx)).
Qed.

(* A step of the traversal, from an accumulator of the invariant whose
   continuations in scope are good. *)
Definition tstep (env : traverse_env) (a a' : acc) : Prop :=
  winv a -> env_good env a -> winv a' ∧ grows a a'.

Lemma tstep_refl (env : traverse_env) (a : acc) : tstep env a a.
Proof. intros H _. split; [ exact H | apply grows_refl ]. Qed.

Lemma tstep_trans (env : traverse_env) (a a1 a2 : acc) :
  tstep env a a1 -> tstep env a1 a2 -> tstep env a a2.
Proof.
  intros H1 H2 Hinv Henv. destruct (H1 Hinv Henv) as [Hinv1 Hg1].
  destruct (H2 Hinv1 (env_good_grows _ _ _ Hg1 Henv)) as [Hinv2 Hg2].
  split; [ exact Hinv2 | exact (grows_trans _ _ _ Hg1 Hg2) ].
Qed.

Lemma tstep_ext (env : traverse_env) (a a' : acc) :
  (winv a -> env_good env a -> ext a a a') -> tstep env a a'.
Proof. intros H Hinv Henv. exact (ext_close a a' Hinv (H Hinv Henv)). Qed.

Lemma tstep_fold {A : Type} (env : traverse_env) (f : acc -> A -> acc)
    (l : list A) (a : acc) :
  (∀ y b, y ∈ l -> tstep env b (f b y)) -> tstep env a (List.fold_left f l a).
Proof.
  revert a. induction l as [ | y l IH]; intros a H; cbn [fold_left].
  - apply tstep_refl.
  - apply (tstep_trans _ _ (f a y)); [ apply H; left; reflexivity | ].
    apply IH. intros y' b Hy'. apply H. right. exact Hy'.
Qed.

(* ------------------------------------------------------------------------ *)
(* The steps of the traversal                                               *)
(* ------------------------------------------------------------------------ *)

Ltac into_split H :=
  repeat match type of H with
  | In _ (_ ++ _) => apply in_app_or in H; destruct H as [H | H]
  | In _ (map _ _) =>
    let y := fresh "y" in let Hy := fresh "Hy" in
    apply in_map_iff in H; destruct H as [y [H Hy]]
  | In _ (flat_map _ _) =>
    let y := fresh "y" in let Hy := fresh "Hy" in
    apply in_flat_map in H; destruct H as [y [Hy H]]
  | In _ (_ :: _) => destruct H as [H | H]
  | In _ [] => destruct H
  | In _ (match ?t with _ => _ end) => destruct t
  end.

Ltac into_close H Hx :=
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  subst; cbn [into_nodes] in Hx;
  repeat match type of Hx with
  | In _ (_ :: _) => destruct Hx as [Hx | Hx]
  | In _ [] => destruct Hx
  end;
  subst.

Ltac no_widget :=
  let fct := fresh "fct" in let H := fresh "H" in
  intros fct H; into_split H;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  subst; cbn [no_mark]; first [ exact I | split; discriminate ].

Ltac nm := cbn [no_mark]; first [ exact I | split; discriminate ].

Ltac ok_tac :=
  first
    [ assumption
    | apply ok_simple
    | apply ok_not_made; intros ?k; discriminate
    | apply ok_made; cbn [acc_next]; lia
    | eapply ok_node_mono; [ | eassumption ]; cbn [acc_next]; lia ].

Lemma ext_cond_any_usage (a0 : acc) (env : traverse_env) (s : simple)
    (a : acc) :
  ext a0 a (cond_any_usage env s a).
Proof.
  unfold cond_any_usage.
  apply (ext_trans _ _ (note_simple s a)); [ apply ext_note_simple | ].
  destruct (env_current_code_id env) as [id | ]; apply ext_add_fact;
    try (nm).
  - intros x [<- | []]. ok_tac.
  - intros x [].
Qed.

Lemma ext_cond_alias (a0 : acc) (env : traverse_env) (from to_ : node)
    (a : acc) :
  ok_node a0 a to_ -> ext a0 a (cond_alias env from to_ a).
Proof.
  intros H. unfold cond_alias.
  destruct (env_current_code_id env) as [id | ]; apply ext_add_fact;
    try (nm); intros x [<- | []]; exact H.
Qed.

Lemma fresh_list_spec (n : nat) (a : acc) :
  acc_facts (snd (fresh_list n a)) = acc_facts a
  ∧ acc_code_deps (snd (fresh_list n a)) = acc_code_deps a
  ∧ acc_apply_deps (snd (fresh_list n a)) = acc_apply_deps a
  ∧ acc_closure_deps (snd (fresh_list n a)) = acc_closure_deps a
  ∧ (acc_next a <= acc_next (snd (fresh_list n a)))%positive
  ∧ ∀ x, x ∈ fst (fresh_list n a) ->
      ∃ m, x = Node_made m ∧ (acc_next a <= m)%positive
           ∧ (m < acc_next (snd (fresh_list n a)))%positive.
Proof.
  revert a. induction n as [ | n IH]; intros a; cbn [fresh_list].
  - cbn. repeat split; [ lia | intros x [] ].
  - cbn [fresh]. cbv beta iota.
    match goal with
    | |- context [fresh_list n ?b] =>
      destruct (IH b) as (H1 & H2 & H3 & H4 & H5 & H6);
      destruct (fresh_list n b) as [xs a2] eqn:E
    end.
    cbn [fst snd acc_next acc_facts acc_code_deps acc_apply_deps
      acc_closure_deps] in *.
    repeat split; auto; [ lia | ].
    intros y [<- | Hy].
    + exists (acc_next a). split; [ reflexivity | lia ].
    + destruct (H6 y Hy) as (m & -> & Hm1 & Hm2). exists m.
      split; [ reflexivity | lia ].
Qed.

Lemma ext_fresh_list (a0 : acc) (n : nat) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (snd (fresh_list n a))
  ∧ ∀ x, x ∈ fst (fresh_list n a) -> ok_node a0 (snd (fresh_list n a)) x.
Proof.
  intros Hle. destruct (fresh_list_spec n a) as (H1 & H2 & H3 & H4 & H5 & H6).
  split; [ apply ext_same; auto | ].
  intros x Hx. destruct (H6 x Hx) as (m & -> & Hm1 & Hm2).
  apply ok_made; lia.
Qed.

Lemma lookup_in_conts (env : traverse_env) (k : continuation)
    (params : list node) :
  lookup k (env_conts env) = Some params -> (k, params) ∈ env_conts env.
Proof. apply FlambdaMapProofs.lookup_in. Qed.

Lemma ext_find_cont (a0 : acc) (env : traverse_env) (k : continuation)
    (count : nat) (a : acc) :
  env_good env a0 -> (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (snd (find_cont env k count a))
  ∧ ∀ x, x ∈ fst (find_cont env k count a) ->
      ok_node a0 (snd (find_cont env k count a)) x.
Proof.
  intros Henv Hle. unfold find_cont.
  destruct (lookup k (env_conts env)) as [params | ] eqn:E.
  - cbn [fst snd]. split; [ apply ext_refl | ].
    intros x Hx. apply ok_good.
    exact (Henv k params x (lookup_in_conts _ _ _ E) Hx).
  - destruct (ext_fresh_list a0 count a Hle) as [H1 H2].
    destruct (fresh_list count a) as [params b] eqn:Eb.
    cbn [fst snd] in *. split.
    + apply (ext_trans _ _ _ _ H1). apply ext_add_facts.
      * intros fct x Hin Hx. into_split Hin. into_close Hin Hx.
      * no_widget.
    + intros x Hx. exact (H2 x Hx).
Qed.

Lemma ext_block_deps (a0 : acc) (base : node) (fields : list simple)
    (a : acc) :
  ok_node a0 a base -> ext a0 a (block_deps base fields a).
Proof.
  intros H. unfold block_deps.
  destruct (note_simples_fields fields a) as (H1 & _).
  apply (ext_trans _ _ (note_simples fields a));
    [ apply ext_note_simples | ].
  apply ext_add_facts.
  - intros fct x Hin Hx. into_split Hin; into_close Hin Hx;
      eapply ok_node_mono; try eassumption; rewrite H1; lia.
  - no_widget.
Qed.

Lemma ext_traverse_prim (a0 : acc) (env : traverse_env) (x : variable)
    (p : prim) (args : list simple) (a : acc) :
  ext a0 a (traverse_prim env x p args a).
Proof.
  unfold traverse_prim.
  assert (Hacc : ∀ f s b,
             f <> known -> f <> cid ->
             ext a0 b (add_fact (Fact_accessor (Node_variable x) f
                                   (node_of_simple s)) (note_simple s b))).
  { intros f s b Hf Hf2. apply (ext_trans _ _ (note_simple s b));
      [ apply ext_note_simple | ].
    apply ext_add_fact.
    - intros y [<- | []]. ok_tac.
    - exact (conj Hf Hf2). }
  assert (Hdefault :
    ext a0 a
      (add_facts
         (Fact_any_source (Node_variable x)
          :: map (fun from => Fact_use (Node_variable x) from)
               (free_names_of_simples args))
         (if prim_has_arbitrary_effects p
          then cond_any_usage env (Var x) a else a))).
  { apply (ext_trans _ _ (if prim_has_arbitrary_effects p
                          then cond_any_usage env (Var x) a else a)).
    - destruct (prim_has_arbitrary_effects p);
        [ apply ext_cond_any_usage | apply ext_refl ].
    - apply ext_add_facts.
      + intros fct y Hin Hy. into_split Hin; into_close Hin Hy; ok_tac.
      + no_widget. }
  destruct p as [ u | b | v | h | r ];
    [ destruct u | destruct b | destruct v | destruct h | destruct r ];
    repeat match goal with
    | |- ext _ _ (match ?t with _ => _ end) => destruct t
    end;
    try exact Hdefault;
    try (apply ext_block_deps; ok_tac);
    try (apply Hacc; discriminate);
    try apply ext_refl.
  - match goal with
    | |- ext _ _ (add_fact _ ?b) => apply (ext_trans _ _ b)
    end; [ apply Hacc; discriminate | ].
    apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
    nm.
  - apply (ext_trans _ _ (note_simple s a)); [ apply ext_note_simple | ].
    apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
    nm.
Qed.

Lemma ext_record_set (a0 : acc) (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) (a : acc) :
  (∀ base code, (base, code) ∈ closures -> ok_node a0 a base) ->
  ext a0 a (record_set_of_closures_deps env closures function_slots
              value_slots a).
Proof.
  intros H. unfold record_set_of_closures_deps. apply ext_fold.
  intros [base code] b Hin Hle. cbv beta iota.
  assert (Hb : ok_node a0 b base)
    by exact (ok_node_mono _ _ _ _ Hle (H _ _ Hin)).
  set (b1 := match code with
             | Some id => push_closure_dep _ b
             | None => b
             end).
  assert (H1 : ext a0 b b1).
  { subst b1. destruct code; [ apply ext_push_closure_dep; exact Hb
                             | apply ext_refl ]. }
  apply (ext_trans _ _ _ _ H1).
  match goal with
  | |- ext _ _ (add_facts _ (note_simples ?l _)) =>
    destruct (note_simples_fields l b1) as (Hn & _);
    apply (ext_trans _ _ (note_simples l b1)); [ apply ext_note_simples | ]
  end.
  apply ext_add_facts.
  - intros fct x Hfct Hx. into_split Hfct; into_close Hfct Hx;
      apply (ok_node_mono _ b); [ | exact Hb | | exact Hb ];
      rewrite Hn; exact (ext_next _ _ _ H1).
  - no_widget.
Qed.

Lemma ext_closures_of_set (a0 : acc) (x : variable) (slot : function_slot)
    (others : list (function_slot * variable))
    (decls : list (function_slot * code_id)) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (snd (closures_of_set x slot others decls a))
  ∧ ∀ f name id, (f, name, id) ∈ fst (closures_of_set x slot others decls a) ->
      ok_node a0 (snd (closures_of_set x slot others decls a)) name.
Proof.
  revert a. induction decls as [ | [f id] decls IH]; intros a Hle;
    cbn [closures_of_set].
  - cbn [fst snd]. split; [ apply ext_refl | intros f name id [] ].
  - match goal with
    | |- context [let '(_, _) := ?t in _] =>
      assert (Ht : ext a0 a (snd t) ∧ ok_node a0 (snd t) (fst t));
      [ | destruct t as [name b] eqn:E ]
    end.
    { destruct (Pos.eqb f slot);
        [ cbn; split; [ apply ext_refl | ok_tac ] | ].
      destruct (lookup f others);
        [ cbn; split; [ apply ext_refl | ok_tac ] | ].
      split; [ apply ext_fresh | apply ok_fresh; exact Hle ]. }
    cbn [fst snd] in Ht. destruct Ht as [H1 Hname].
    destruct (IH b) as [H2 H3]; [ pose proof (ext_next _ _ _ H1); lia | ].
    destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
    cbn [fst snd] in *. split; [ exact (ext_trans _ _ _ _ H1 H2) | ].
    intros f' name' id' [Heq | Hin].
    + injection Heq as <- <- <-.
      exact (ok_node_mono _ _ _ _ (ext_next _ _ _ H2) Hname).
    + exact (H3 _ _ _ Hin).
Qed.

Lemma ext_traverse_closure_of_set (a0 : acc) (env : traverse_env)
    (x : variable) (slot : function_slot)
    (function_decls : list (function_slot * code_id))
    (value_slots : list (value_slot * simple)) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (traverse_closure_of_set env x slot function_decls value_slots a).
Proof.
  intros Hle. unfold traverse_closure_of_set. cbv zeta.
  destruct (among slot _); [ | apply ext_refl ].
  match goal with
  | |- context [closures_of_set ?x ?s ?o ?d a] =>
    destruct (ext_closures_of_set a0 x s o d a Hle) as [H1 H2];
    destruct (closures_of_set x s o d a) as [closures b] eqn:E
  end.
  cbn [fst snd] in *. apply (ext_trans _ _ _ _ H1).
  apply ext_record_set. intros base code Hin.
  apply in_map_iff in Hin. destruct Hin as [[[f name] id] [Heq Hin]].
  injection Heq as <- _. exact (H2 _ _ _ Hin).
Qed.

Lemma ext_traverse_named (a0 : acc) (env : traverse_env) (x : variable)
    (defining_expr : named) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (traverse_named env x defining_expr a).
Proof.
  intros Hle. unfold traverse_named.
  destruct defining_expr as [ s | p args | id vs | slot decls vs | w c
                            | m w c | mf mt c ].
  - apply (ext_trans _ _ (note_simple s a)); [ apply ext_note_simple | ].
    apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
    nm.
  - apply ext_traverse_prim.
  - apply ext_record_set. intros base code [Heq | []].
    injection Heq as <- _. ok_tac.
  - apply ext_traverse_closure_of_set. exact Hle.
  - apply (ext_trans _ _ (note_simple c a)); [ apply ext_note_simple | ].
    apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
    nm.
  - apply (ext_trans _ _ (note_simple c a)); [ apply ext_note_simple | ].
    apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
    nm.
  - apply (ext_trans _ _ (note_simple c a)); [ apply ext_note_simple | ].
    apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
    nm.
Qed.

Lemma ext_traverse_static_binding (a0 : acc) (env : traverse_env)
    (binding : static_binding) (a : acc) :
  ext a0 a (traverse_static_binding env binding a).
Proof.
  unfold traverse_static_binding.
  destruct binding as [ | | s const]; [ apply ext_refl | apply ext_refl | ].
  destruct const as [ id vs | slot syms decls vs | tag fields
                    | contents | str | [ | f fields] ].
  - apply ext_record_set. intros base code [Heq | []].
    injection Heq as <- _. ok_tac.
  - apply ext_record_set. intros base code [Heq | []].
    injection Heq as <- _. ok_tac.
  - apply ext_block_deps. ok_tac.
  - unfold boxed_number_facts. apply ext_add_facts.
    + intros fct y Hin Hy. repeat match goal with
      | H : context [match ?t with _ => _ end] |- _ => destruct t
      end; into_split Hin; into_close Hin Hy; ok_tac.
    + intros fct H. repeat match goal with
      | H : context [match ?t with _ => _ end] |- _ => destruct t
      end; into_split H; subst; nm.
  - apply ext_add_fact; [ intros y [<- | []]; ok_tac
                        | nm ].
  - apply ext_add_fact; [ intros y [<- | []]; ok_tac
                        | nm ].
  - apply ext_block_deps. ok_tac.
Qed.

Lemma fresh_spec (a0 c : acc) (x : node) (b : acc) :
  fresh c = (x, b) -> (acc_next a0 <= acc_next c)%positive ->
  x = Node_made (acc_next c) ∧ acc_next b = Pos.succ (acc_next c)
  ∧ ext a0 c b ∧ ok_node a0 b x.
Proof.
  intros E Hle. pose proof (ext_fresh a0 c) as H1.
  pose proof (ok_fresh a0 c Hle) as H2. rewrite E in H1, H2.
  unfold fresh in E. injection E as <- <-. cbn in *. auto.
Qed.

Lemma indexed_in {A : Type} (l : list A) (i : nat) (x : A) :
  (i, x) ∈ indexed l -> x ∈ l.
Proof. unfold indexed. apply in_combine_r. Qed.

Lemma group_by_sizes_in {A : Type} (sizes : list nat) (l g : list A)
    (x : A) :
  g ∈ group_by_sizes sizes l -> x ∈ g -> x ∈ l.
Proof.
  revert l. induction sizes as [ | n sizes IH]; intros l Hg Hx;
    cbn [group_by_sizes] in Hg; [ destruct Hg | ].
  rewrite <- (firstn_skipn n l). apply in_or_app.
  destruct Hg as [<- | Hg]; [ left; exact Hx | ].
  right. exact (IH _ Hg Hx).
Qed.

Lemma group_in {A : Type} (ar : arity) (l g : list A) (x : A) :
  g ∈ at_least_one_group (group_by_parameter ar l) -> x ∈ g -> x ∈ l.
Proof.
  unfold at_least_one_group, group_by_parameter.
  destruct (group_by_sizes _ l) eqn:E.
  - intros [<- | []] [].
  - intros Hg Hx. rewrite <- E in Hg. exact (group_by_sizes_in _ _ _ _ Hg Hx).
Qed.

Ltac nexts :=
  repeat match goal with
  | H : ext _ ?b ?c |- _ =>
    lazymatch goal with
    | _ : (acc_next b <= acc_next c)%positive |- _ => fail
    | _ => pose proof (ext_next _ _ _ H)
    end
  end.

Ltac mono :=
  nexts; eapply ok_node_mono; [ | eassumption ];
  cbn [acc_next add_fact add_facts push_apply_dep push_closure_dep
       add_code_dep] in *; lia.

Ltac fresh_step a0 c x b E Hx :=
  let Hn := fresh "Hn" in let He := fresh "He" in let Ho := fresh "Ho" in
  destruct (fresh c) as [x b] eqn:E;
  destruct (fresh_spec a0 c x b E) as (Hx & Hn & He & Ho);
  [ nexts; lia | ].

Lemma ext_create_known (a0 : acc) (id : code_id) (params returns : list node)
    (exn : node) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  (∀ x, x ∈ params -> ok_node a0 a x) ->
  ext a0 a (snd (create_known_arity_call_witness id params returns exn a))
  ∧ ok_node a0 (snd (create_known_arity_call_witness id params returns exn a))
      (fst (create_known_arity_call_witness id params returns exn a)).
Proof.
  intros Hle Hp. unfold create_known_arity_call_witness.
  fresh_step a0 a w b E Hw. cbv zeta. cbn [fst snd].
  split; [ | exact Ho ].
  apply (ext_trans _ _ _ _ He). apply ext_add_facts; [ | no_widget ].
  intros fct x Hin Hx. into_split Hin; into_close Hin Hx;
    try exact Ho.
  eapply ok_node_mono; [ | apply Hp; eapply indexed_in; eassumption ].
  rewrite Hn. lia.
Qed.

Lemma ext_create_tupled (a0 : acc) (id : code_id) (params returns : list node)
    (exn : node) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  (∀ x, x ∈ params -> ok_node a0 a x) ->
  ext a0 a
    (snd (create_unknown_arity_tupled_call_witnesses id params returns exn a))
  ∧ ∀ x,
      x ∈ fst (create_unknown_arity_tupled_call_witnesses id params returns
                 exn a) ->
      ok_node a0
        (snd (create_unknown_arity_tupled_call_witnesses id params returns
                exn a)) x.
Proof.
  intros Hle Hp. unfold create_unknown_arity_tupled_call_witnesses.
  fresh_step a0 a w b E Hw.
  pose proof (ext_next _ _ _ He) as Hb.
  fresh_step a0 b u c E2 Hu.
  pose proof (ext_next _ _ _ He0) as Hc.
  fresh_step a0 c k d E3 Hk.
  cbv zeta. cbn [fst snd].
  assert (Hpd : ∀ x, x ∈ params -> ok_node a0 d x).
  { intros x Hx. eapply ok_node_mono; [ | exact (Hp x Hx) ]. lia. }
  assert (Hwd : ok_node a0 d w) by (eapply ok_node_mono; [ | exact Ho ]; lia).
  assert (Hud : ok_node a0 d u)
    by (eapply ok_node_mono; [ | exact Ho0 ]; lia).
  split.
  - apply (ext_trans _ _ _ _ He). apply (ext_trans _ _ _ _ He0).
    apply (ext_trans _ _ _ _ He1). apply ext_add_facts; [ | no_widget ].
    intros fct x Hin Hx. into_split Hin; into_close Hin Hx;
      try ok_tac.
    apply Hpd. eapply indexed_in. eassumption.
  - intros x [<- | []]. cbn [acc_next add_facts].
    exact Hwd.
Qed.

Lemma ext_witness_deps (a0 : acc) (id : code_id) (returns : list node)
    (exn : node) (pw : list (list node * node)) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  (∀ first w, (first, w) ∈ pw ->
     ok_node a0 a w ∧ ∀ x, x ∈ first -> ok_node a0 a x) ->
  ext a0 a (unknown_arity_witness_deps id returns exn pw a).
Proof.
  revert a. induction pw as [ | [first w] rest IH]; intros a Hle Hpw;
    cbn [unknown_arity_witness_deps]; [ apply ext_refl | ].
  destruct (Hpw first w (or_introl eq_refl)) as [Hw Hfirst].
  set (b := add_facts _ a).
  assert (Hbn : acc_next b = acc_next a) by reflexivity.
  assert (H1 : ext a0 a b).
  { apply ext_add_facts; [ | no_widget ].
    intros fct x Hin Hx. into_split Hin; into_close Hin Hx; try exact Hw.
    apply Hfirst. eapply indexed_in. eassumption. }
  apply (ext_trans _ _ _ _ H1).
  assert (Hrest : ∀ first' w', (first', w') ∈ rest ->
            ok_node a0 b w' ∧ ∀ x, x ∈ first' -> ok_node a0 b x).
  { intros first' w' Hin. destruct (Hpw _ _ (or_intror Hin)) as [H2 H3].
    split; [ exact H2 | exact H3 ]. }
  destruct rest as [ | [g nw] rest'].
  - apply ext_add_facts; [ | no_widget ].
    intros fct x Hin Hx. into_split Hin; into_close Hin Hx; exact Hw.
  - fresh_step a0 b v c E Hv.
    cbv zeta.
    destruct (Hrest g nw (or_introl eq_refl)) as [Hnw _].
    assert (Hcv : ok_node a0 c v) by exact Ho.
    set (d := add_facts _ c).
    assert (Hdn : acc_next d = acc_next c) by reflexivity.
    assert (H2 : ext a0 c d).
    { apply ext_add_facts; [ | no_widget ].
      intros fct x Hin Hx. into_split Hin; into_close Hin Hx; try exact Hcv.
      eapply ok_node_mono; [ | exact Hw ]. lia. }
    apply (ext_trans _ _ _ _ He). apply (ext_trans _ _ _ _ H2).
    apply IH; [ lia | ].
    intros first' w' Hin. destruct (Hrest _ _ Hin) as [H3 H4].
    split; [ eapply ok_node_mono; [ | exact H3 ] | intros x Hx;
             eapply ok_node_mono; [ | exact (H4 x Hx) ] ]; lia.
Qed.

Lemma ext_create_non_tupled (a0 : acc) (id : code_id) (ar : arity)
    (params returns : list node) (exn : node) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  (∀ x, x ∈ params -> ok_node a0 a x) ->
  ext a0 a
    (snd (create_unknown_arity_non_tupled_call_witnesses id ar params
            returns exn a))
  ∧ ∀ x,
      x ∈ fst (create_unknown_arity_non_tupled_call_witnesses id ar params
                 returns exn a) ->
      ok_node a0
        (snd (create_unknown_arity_non_tupled_call_witnesses id ar params
                returns exn a)) x.
Proof.
  intros Hle Hp. unfold create_unknown_arity_non_tupled_call_witnesses.
  cbv zeta.
  set (groups := at_least_one_group (group_by_parameter ar params)).
  destruct (ext_fresh_list a0 (length groups) a Hle) as [H1 H1o].
  destruct (fresh_list (length groups) a) as [ws b] eqn:E.
  cbn [fst snd] in *.
  pose proof (ext_next _ _ _ H1) as Hn1.
  assert (H2 : ext a0 b
                 (unknown_arity_witness_deps id returns exn (combine groups ws)
                    b)).
  { apply ext_witness_deps; [ lia | ].
    intros first w Hin. split.
    - exact (H1o w (in_combine_r _ _ _ _ Hin)).
    - intros x Hx. apply in_combine_l in Hin.
      eapply ok_node_mono; [ exact Hn1 | ].
      apply Hp. exact (group_in ar params first x Hin Hx). }
  split; [ exact (ext_trans _ _ _ _ H1 H2) | ].
  intros x Hx. eapply ok_node_mono; [ exact (ext_next _ _ _ H2) | ].
  exact (H1o x Hx).
Qed.

Lemma ext_create_unknown (a0 : acc) (id : code_id) (is_tupled : bool)
    (ar : arity) (params returns : list node) (exn : node) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  (∀ x, x ∈ params -> ok_node a0 a x) ->
  ext a0 a
    (snd (create_unknown_arity_call_witnesses id is_tupled ar params
            returns exn a))
  ∧ ∀ x,
      x ∈ fst (create_unknown_arity_call_witnesses id is_tupled ar params
                 returns exn a) ->
      ok_node a0
        (snd (create_unknown_arity_call_witnesses id is_tupled ar params
                returns exn a)) x.
Proof.
  intros Hle Hp. unfold create_unknown_arity_call_witnesses.
  destruct is_tupled;
    [ apply ext_create_tupled | apply ext_create_non_tupled ]; assumption.
Qed.

Lemma ext_prepare_code (a0 : acc) (id : code_id) (c : code) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (prepare_code id c a).
Proof.
  intros Hle. unfold prepare_code.
  destruct (ext_fresh_list a0 (length (code_result_kinds c)) a Hle)
    as [H1 H1o].
  destruct (fresh_list _ a) as [returns b1] eqn:E1. cbn [fst snd] in *.
  cbv beta iota.
  fresh_step a0 b1 exn b2 E2 Hexn. cbv beta iota.
  fresh_step a0 b2 mc b3 E3 Hmc. cbv beta iota.
  destruct (ext_fresh_list a0 (length (code_params_kinds c)) b3)
    as [H4 H4o]; [ nexts; lia | ].
  destruct (fresh_list _ b3) as [params b4] eqn:E4. cbn [fst snd] in *.
  cbv beta iota.
  destruct (ext_create_known a0 id params returns exn b4) as [H5 H5o];
    [ nexts; lia | exact H4o | ].
  destruct (create_known_arity_call_witness id params returns exn b4)
    as [known b5] eqn:E5. cbn [fst snd] in *. cbv beta iota.
  destruct (ext_create_unknown a0 id (code_is_tupled c) (code_params_arity c)
              params returns exn b5) as [H6 H6o];
    [ nexts; lia | intros x Hx; pose proof (H4o x Hx); mono | ].
  destruct (create_unknown_arity_call_witnesses _ _ _ _ _ _ b5)
    as [unknown b6] eqn:E6. cbn [fst snd] in *. cbv beta iota zeta.
  apply (ext_trans _ _ _ _ H1). apply (ext_trans _ _ _ _ He).
  apply (ext_trans _ _ _ _ He0). apply (ext_trans _ _ _ _ H4).
  apply (ext_trans _ _ _ _ H5). apply (ext_trans _ _ _ _ H6).
  match goal with
  | |- ext _ _ (add_code_dep _ _ ?b) => apply (ext_trans _ _ b)
  end.
  { apply ext_add_fact; [ intros y [<- | []]; ok_tac
                        | nm ]. }
  apply ext_add_code_dep.
  cbn [code_dep_nodes cd_my_closure cd_exn cd_return acc_next add_fact
       add_facts].
  intros x [<- | [<- | Hx]]; [ mono | mono | ].
  pose proof (H1o x Hx). mono.
Qed.

Lemma ext_prepare_binding (a0 : acc) (binding : static_binding) (a : acc) :
  (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (prepare_binding binding a).
Proof.
  intros Hle. destruct binding; cbn [prepare_binding];
    [ apply ext_prepare_code; exact Hle | apply ext_refl | apply ext_refl ].
Qed.

(* ------------------------------------------------------------------------ *)
(* Calls                                                                    *)
(* ------------------------------------------------------------------------ *)

Lemma note_simple_fields (s : simple) (a : acc) :
  acc_next (note_simple s a) = acc_next a
  ∧ acc_facts (note_simple s a) = acc_facts a
  ∧ acc_code_deps (note_simple s a) = acc_code_deps a
  ∧ acc_apply_deps (note_simple s a) = acc_apply_deps a
  ∧ acc_closure_deps (note_simple s a) = acc_closure_deps a.
Proof. destruct s; cbn; auto. Qed.

Lemma winv_add_widget (a : acc) (p : positive) (n : node) :
  winv a -> (p < acc_next a)%positive ->
  (∀ fct x, fct ∈ acc_facts a -> x ∈ into_nodes fct -> made_lt x p) ->
  (∀ w, widget a w -> made_lt w p) ->
  (∀ id cd x, (id, cd) ∈ acc_code_deps a -> x ∈ code_dep_nodes cd ->
     made_lt x p) ->
  (∀ d, d ∈ acc_apply_deps a -> made_lt (ad_apply_call_witness d) p) ->
  (∀ d, d ∈ acc_closure_deps a ->
     made_lt (cld_let_bound_name_of_the_closure d) p) ->
  winv (add_fact (Fact_accessor (Node_made p) known n) a).
Proof.
  intros Hinv Hp Hfacts Hwl Hc Hap Hcl.
  assert (Hne : ∀ x, made_lt x p -> x <> Node_made p).
  { intros x Hx ->. specialize (Hx p eq_refl). lia. }
  assert (Hwid : ∀ w, widget (add_fact (Fact_accessor (Node_made p) known n)
                                 a) w ->
                   w = Node_made p ∨ widget a w).
  { intros w [[m [Hin | Hin]] | [c [Hin | Hin]]].
    - injection Hin as <- _. left. reflexivity.
    - right. left. exists m. exact Hin.
    - discriminate Hin.
    - right. right. exists c. exact Hin. }
  assert (Hgood : ∀ x, good a x -> made_lt x p ->
            good (add_fact (Fact_accessor (Node_made p) known n) a) x).
  { intros x [Hlt Hnw] Hxp. split; [ exact Hlt | ].
    intros Hx. destruct (Hwid x Hx) as [-> | H];
      [ exact (Hne _ Hxp eq_refl) | exact (Hnw H) ]. }
  constructor.
  - cbn [acc_next acc_facts add_fact add_facts app].
    intros fct x [<- | Hin] Hx.
    + destruct Hx as [<- | []]. intros k Hk. injection Hk as <-. exact Hp.
    + exact (wi_into a Hinv _ _ Hin Hx).
  - intros w Hw. destruct (Hwid w Hw) as [-> | H];
      [ exists p; reflexivity | exact (wi_made a Hinv w H) ].
  - cbn [acc_facts add_fact add_facts app].
    intros w m fct Hw Hfct Hx. destruct Hw as [Hw | Hw].
    + injection Hw as <- <-. destruct Hfct as [<- | Hfct];
        [ split; reflexivity | ].
      exfalso. exact (Hne _ (Hfacts _ _ Hfct Hx) eq_refl).
    + destruct Hfct as [<- | Hfct].
      * destruct Hx as [<- | []]. exfalso.
        apply (Hne (Node_made p) (Hfacts _ _ Hw (or_introl eq_refl))).
        reflexivity.
      * exact (wi_widget a Hinv _ _ _ Hw Hfct Hx).
  - intros id cd x Hin Hx.
    exact (Hgood _ (wi_code_deps a Hinv _ _ _ Hin Hx) (Hc _ _ _ Hin Hx)).
  - intros d Hin. exact (Hgood _ (wi_apply_deps a Hinv _ Hin) (Hap _ Hin)).
  - intros d Hin.
    exact (Hgood _ (wi_closure_deps a Hinv _ Hin) (Hcl _ Hin)).
  - intros w Hw. destruct (Hwid w Hw) as [-> | H].
    + intros k Hk. injection Hk as <-. exact Hp.
    + exact (wi_lt a Hinv w H).
  - cbn [acc_facts add_fact add_facts app].
    intros c w [Hin | Hin]; [ discriminate Hin | ].
    right. exact (wi_called a Hinv _ _ Hin).
  - cbn [acc_facts add_fact add_facts app].
    intros f i w [Hin | Hin]; [ discriminate Hin | ].
    destruct (wi_args a Hinv _ _ _ Hin) as [c Hc']. exists c. right.
    exact Hc'.
  - cbn [acc_facts add_fact add_facts app].
    intros c w [Hin | Hin]; [ discriminate Hin | ].
    destruct (wi_witness a Hinv _ _ Hin) as [k Hk]. exists k.
    intros fct [<- | Hfct] Hx; [ | exact (Hk _ Hfct Hx) ].
    exfalso. destruct Hx as [Hx | []].
    exact (Hne w (Hwl w (or_intror (ex_intro _ c Hin))) (eq_sym Hx)).
Qed.

Lemma winv_fresh (a : acc) :
  winv a -> winv (snd (fresh a)) ∧ good (snd (fresh a)) (fst (fresh a))
            ∧ grows a (snd (fresh a)).
Proof.
  intros Hinv.
  pose proof (ext_close a (snd (fresh a)) Hinv (ext_fresh a a)) as [H1 H2].
  split; [ exact H1 | split; [ | exact H2 ] ].
  apply (ok_close a); [ exact Hinv | apply ext_fresh | ].
  apply ok_fresh. lia.
Qed.

Lemma winv_add_allowed (a : acc) (L : list fact) :
  winv a ->
  (∀ fct x, fct ∈ L -> x ∈ into_nodes fct ->
     good a x ∨ ∃ n, Fact_accessor x known n ∈ acc_facts a
                     ∧ widget_fact_ok fct n) ->
  (∀ fct, fct ∈ L -> no_mark fct) ->
  winv (add_facts L a) ∧ grows a (add_facts L a).
Proof.
  intros Hinv Hi Hw.
  assert (Hwid : ∀ w, widget (add_facts L a) w -> widget a w)
    by (intros w; exact (widget_app L a (add_facts L a) w eq_refl Hw)).
  assert (Hgood : ∀ x, good a x -> good (add_facts L a) x).
  { intros x [Hlt Hnw]. split; [ exact Hlt | ].
    intros Hx. exact (Hnw (Hwid _ Hx)). }
  split; [ | split; [ cbn; lia | intros w Hx; left; exact (Hwid _ Hx) ] ].
  constructor; cbn [acc_next acc_facts acc_code_deps acc_apply_deps
    acc_closure_deps add_facts].
  - intros fct x Hin Hx. apply in_app_or in Hin as [Hin | Hin];
      [ | exact (wi_into a Hinv _ _ Hin Hx) ].
    destruct (Hi _ _ Hin Hx) as [[Hlt _] | (n & Hn & _)]; [ exact Hlt | ].
    exact (wi_into a Hinv _ _ Hn (or_introl eq_refl)).
  - intros w Hx. exact (wi_made a Hinv w (Hwid _ Hx)).
  - intros w n fct Hwn Hfct Hx. apply in_app_or in Hwn as [Hwn | Hwn];
      [ destruct (Hw _ Hwn) as [H _]; destruct (H eq_refl) | ].
    apply in_app_or in Hfct as [Hfct | Hfct];
      [ | exact (wi_widget a Hinv _ _ _ Hwn Hfct Hx) ].
    destruct (Hi _ _ Hfct Hx) as [[_ Hnw] | (n' & Hn' & Hok)].
    + destruct (Hnw (or_introl (ex_intro _ n Hwn))).
    + destruct (wi_widget a Hinv _ _ _ Hwn Hn' (or_introl eq_refl))
        as [_ <-].
      exact Hok.
  - intros id cd x Hin Hx. exact (Hgood _ (wi_code_deps a Hinv _ _ _ Hin Hx)).
  - intros d Hin. exact (Hgood _ (wi_apply_deps a Hinv _ Hin)).
  - intros d Hin. exact (Hgood _ (wi_closure_deps a Hinv _ Hin)).
  - intros w Hx. exact (wi_lt a Hinv w (Hwid _ Hx)).
  - intros c w Hin. apply in_app_or in Hin as [Hin | Hin];
      [ destruct (Hw _ Hin) as [_ H]; destruct (H eq_refl) | ].
    apply in_or_app. right. exact (wi_called a Hinv _ _ Hin).
  - intros f i w Hin. apply in_app_or in Hin as [Hin | Hin];
      [ destruct (Hw _ Hin) | ].
    destruct (wi_args a Hinv _ _ _ Hin) as [c Hc]. exists c.
    apply in_or_app. right. exact Hc.
  - intros c w Hin. apply in_app_or in Hin as [Hin | Hin];
      [ destruct (Hw _ Hin) as [_ H]; destruct (H eq_refl) | ].
    destruct (wi_witness a Hinv _ _ Hin) as [k Hk]. exists k.
    intros fct Hfct Hx. apply in_app_or in Hfct as [Hfct | Hfct];
      [ | exact (Hk _ Hfct Hx) ].
    exfalso. destruct (Hi _ _ Hfct Hx) as [[_ Hnw] | (n & Hn & _)].
    + apply Hnw. right. exists c. exact Hin.
    + specialize (Hk _ Hn (or_introl eq_refl)).
      destruct k as [s | ]; cbn [into_kind] in Hk.
      * destruct Hk as [Hk | [i Hk]]; discriminate Hk.
      * destruct Hk as [v Hk]. discriminate Hk.
Qed.

Lemma winv_push_apply_dep (a : acc) (d : apply_dep) :
  winv a -> good a (ad_apply_call_witness d) ->
  winv (push_apply_dep d a) ∧ grows a (push_apply_dep d a).
Proof.
  intros Hinv Hd.
  apply (ext_close a); [ exact Hinv | apply ext_push_apply_dep ].
  apply ok_good. exact Hd.
Qed.

(* ------------------------------------------------------------------------ *)
(* The steps that make call witnesses                                       *)
(* ------------------------------------------------------------------------ *)

(* Facts [L] that put something only into nodes not made, good in [a] or
   made from [a] to [a'], with new call witnesses made from [p0], each
   read off by a node with any usage and put into by facts of one kind,
   and arguments of call witnesses; the deps are made before [p0]. *)
Lemma winv_extend (a a' : acc) (p0 : positive) (L : list fact) :
  winv a ->
  acc_facts a' = L ++ acc_facts a ->
  (acc_next a <= acc_next a')%positive ->
  acc_code_deps a' = acc_code_deps a ->
  acc_apply_deps a' = acc_apply_deps a ->
  acc_closure_deps a' = acc_closure_deps a ->
  (∀ fct x, fct ∈ L -> x ∈ into_nodes fct -> ok_node a a' x) ->
  (∀ w n, Fact_accessor w known n ∉ L) ->
  (∀ c w, Fact_accessor c cid w ∈ L ->
     (∃ k, w = Node_made k ∧ (p0 <= k)%positive ∧ (k < acc_next a)%positive)
     ∧ Fact_any_usage c ∈ acc_facts a'
     ∧ ∃ k, ∀ fct, fct ∈ acc_facts a' -> w ∈ into_nodes fct ->
              into_kind fct w k) ->
  (∀ f i w, Fact_argument f i w ∈ L ->
     ∃ c, Fact_accessor c cid w ∈ acc_facts a') ->
  (∀ id cd x, (id, cd) ∈ acc_code_deps a -> x ∈ code_dep_nodes cd ->
     made_lt x p0) ->
  (∀ d, d ∈ acc_apply_deps a -> made_lt (ad_apply_call_witness d) p0) ->
  (∀ d, d ∈ acc_closure_deps a ->
     made_lt (cld_let_bound_name_of_the_closure d) p0) ->
  winv a'
  ∧ ∀ w, widget a' w ->
      widget a w ∨ ∃ k, w = Node_made k ∧ (p0 <= k)%positive.
Proof.
  intros Hinv Hf Hn Hc Hap Hcl Hi Hk Hm Harg Hc0 Hap0 Hcl0.
  assert (Hwid : ∀ w, widget a' w ->
            widget a w ∨ ∃ k, w = Node_made k ∧ (p0 <= k)%positive
                              ∧ (k < acc_next a)%positive).
  { intros w [[n Hin] | [c Hin]]; rewrite Hf in Hin;
      apply in_app_or in Hin as [Hin | Hin].
    - destruct (Hk _ _ Hin).
    - left. left. exists n. exact Hin.
    - right. exact (proj1 (Hm _ _ Hin)).
    - left. right. exists c. exact Hin. }
  assert (Hgood : ∀ x, good a x -> made_lt x p0 -> good a' x).
  { intros x [Hlt Hnw] Hx0. split; [ exact (made_lt_mono _ _ _ Hlt Hn) | ].
    intros Hw. destruct (Hwid x Hw) as [H | (k & -> & H1 & _)];
      [ exact (Hnw H) | ].
    specialize (Hx0 k eq_refl). lia. }
  assert (Hnot : ∀ fct x, fct ∈ L -> x ∈ into_nodes fct -> ~ widget a x).
  { intros fct x Hfct Hx Hw.
    destruct (Hi _ _ Hfct Hx) as [H | [[_ H] | (k & -> & H1 & H2)]].
    - destruct (wi_made a Hinv x Hw) as [k ->]. exact (H k eq_refl).
    - exact (H Hw).
    - specialize (wi_lt a Hinv _ Hw k eq_refl). lia. }
  split; [ constructor | ].
  - intros fct x Hin Hx. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin].
    + destruct (Hi _ _ Hin Hx) as [H | [[H _] | (k & -> & _ & H2)]].
      * intros k ->. destruct (H k eq_refl).
      * exact (made_lt_mono _ _ _ H Hn).
      * intros k' Hk'. injection Hk' as <-. exact H2.
    + exact (made_lt_mono _ _ _ (wi_into a Hinv _ _ Hin Hx) Hn).
  - intros w Hw. destruct (Hwid w Hw) as [H | (k & -> & _)];
      [ exact (wi_made a Hinv w H) | exists k; reflexivity ].
  - intros w n fct Hw' Hfct Hx. rewrite Hf in Hw', Hfct.
    apply in_app_or in Hw' as [Hw' | Hw']; [ destruct (Hk _ _ Hw') | ].
    apply in_app_or in Hfct as [Hfct | Hfct].
    + exfalso. apply (Hnot _ _ Hfct Hx). left. exists n. exact Hw'.
    + exact (wi_widget a Hinv w n fct Hw' Hfct Hx).
  - intros id cd x Hin Hx. rewrite Hc in Hin.
    exact (Hgood _ (wi_code_deps a Hinv _ _ _ Hin Hx) (Hc0 _ _ _ Hin Hx)).
  - intros d Hin. rewrite Hap in Hin.
    exact (Hgood _ (wi_apply_deps a Hinv _ Hin) (Hap0 _ Hin)).
  - intros d Hin. rewrite Hcl in Hin.
    exact (Hgood _ (wi_closure_deps a Hinv _ Hin) (Hcl0 _ Hin)).
  - intros w Hw. destruct (Hwid w Hw) as [H | (k & -> & _ & H2)].
    + exact (made_lt_mono _ _ _ (wi_lt a Hinv w H) Hn).
    + intros k' Hk'. injection Hk' as <-. lia.
  - intros c w Hin. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin];
      [ exact (proj1 (proj2 (Hm _ _ Hin))) | ].
    rewrite Hf. apply in_or_app. right. exact (wi_called a Hinv _ _ Hin).
  - intros f i w Hin. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin]; [ exact (Harg _ _ _ Hin) | ].
    destruct (wi_args a Hinv _ _ _ Hin) as [c Hc']. exists c. rewrite Hf.
    apply in_or_app. right. exact Hc'.
  - intros c w Hin. rewrite Hf in Hin.
    apply in_app_or in Hin as [Hin | Hin];
      [ exact (proj2 (proj2 (Hm _ _ Hin))) | ].
    destruct (wi_witness a Hinv _ _ Hin) as [k Hk']. exists k.
    intros fct Hfct Hx. rewrite Hf in Hfct.
    apply in_app_or in Hfct as [Hfct | Hfct]; [ | exact (Hk' _ Hfct Hx) ].
    exfalso. apply (Hnot _ _ Hfct Hx). right. exists c. exact Hin.
  - intros w Hw. destruct (Hwid w Hw) as [H | (k & -> & H1 & _)];
      [ left; exact H | right; exists k; split; [ reflexivity | exact H1 ] ].
Qed.

(* An alias into a call witness that nothing puts anything into yet. *)
Lemma winv_add_alias_witness (a : acc) (fct : fact) (w s : node) :
  winv a -> into_kind fct w (Some s) ->
  (∀ fct', fct' ∈ acc_facts a -> w ∉ into_nodes fct') ->
  made_lt w (acc_next a) ->
  winv (add_fact fct a) ∧ grows a (add_fact fct a).
Proof.
  intros Hinv Hkind Hno Hlt.
  assert (Hinto : into_nodes fct = [w]).
  { destruct Hkind as [-> | [i ->]]; reflexivity. }
  assert (Hnm : no_mark fct) by (destruct Hkind as [-> | [i ->]]; exact I).
  assert (Hwid : ∀ x, widget (add_fact fct a) x -> widget a x).
  { intros x. apply (widget_app [fct] a); [ reflexivity | ].
    intros f' [<- | []]. exact Hnm. }
  assert (Hgood : ∀ x, good a x -> good (add_fact fct a) x).
  { intros x [H1 H2]. split; [ exact H1 | intros H; exact (H2 (Hwid x H)) ]. }
  split; [ | split; [ cbn; lia | intros x Hx; left; exact (Hwid x Hx) ] ].
  constructor; cbn [acc_next acc_facts acc_code_deps acc_apply_deps
    acc_closure_deps add_fact add_facts app].
  - intros f' x [<- | Hin] Hx.
    + rewrite Hinto in Hx. destruct Hx as [<- | []]. exact Hlt.
    + exact (wi_into a Hinv _ _ Hin Hx).
  - intros x Hx. exact (wi_made a Hinv x (Hwid x Hx)).
  - intros x n f' Hr Hf' Hx. destruct Hr as [Hr | Hr].
    + destruct Hkind as [Hk | [i Hk]]; rewrite Hk in Hr; discriminate Hr.
    + destruct Hf' as [<- | Hf'];
        [ | exact (wi_widget a Hinv _ _ _ Hr Hf' Hx) ].
      exfalso. rewrite Hinto in Hx. destruct Hx as [<- | []].
      exact (Hno _ Hr (or_introl eq_refl)).
  - intros id cd x Hin Hx. exact (Hgood _ (wi_code_deps a Hinv _ _ _ Hin Hx)).
  - intros d Hin. exact (Hgood _ (wi_apply_deps a Hinv _ Hin)).
  - intros d Hin. exact (Hgood _ (wi_closure_deps a Hinv _ Hin)).
  - intros x Hx. exact (wi_lt a Hinv x (Hwid x Hx)).
  - intros c x [Hin | Hin].
    + destruct Hkind as [Hk | [i Hk]]; rewrite Hk in Hin; discriminate Hin.
    + right. exact (wi_called a Hinv _ _ Hin).
  - intros f i x [Hin | Hin].
    + destruct Hkind as [Hk | [j Hk]]; rewrite Hk in Hin; discriminate Hin.
    + destruct (wi_args a Hinv _ _ _ Hin) as [c Hc]. exists c. right.
      exact Hc.
  - intros c x [Hin | Hin].
    + destruct Hkind as [Hk | [i Hk]]; rewrite Hk in Hin; discriminate Hin.
    + destruct (node_eq_dec x w) as [-> | Hne].
      * exists (Some s). intros f' [<- | Hf'] Hx; [ exact Hkind | ].
        destruct (Hno _ Hf' Hx).
      * destruct (wi_witness a Hinv _ _ Hin) as [k Hk]. exists k.
        intros f' [<- | Hf'] Hx; [ | exact (Hk _ Hf' Hx) ].
        rewrite Hinto in Hx. destruct Hx as [Hx | []].
        destruct (Hne (eq_sym Hx)).
Qed.

Lemma cond_alias_kind (env : traverse_env) (from to_ : node) (a : acc) :
  ∃ fct, cond_alias env from to_ a = add_fact fct a
         ∧ into_kind fct to_ (Some from).
Proof.
  unfold cond_alias. destruct (env_current_code_id env) as [id | ].
  - eexists. split; [ reflexivity | ]. right. exists (Node_code_id id).
    reflexivity.
  - eexists. split; [ reflexivity | ]. left. reflexivity.
Qed.

Lemma good_made_ne (a : acc) (x : node) (k : positive) :
  good a x -> (acc_next a <= k)%positive -> x <> Node_made k.
Proof. intros [H _] Hk ->. specialize (H k eq_refl). lia. Qed.

(* The call of known arity makes its witness, a call witness, and its
   widget. *)
Lemma winv_make_known (env : traverse_env) (ap : apply_expr)
    (returns : list node) (exn : node) (a : acc) :
  winv a -> (∀ x, x ∈ exn :: returns -> good a x) ->
  winv (snd (make_known_arity_apply_widget env ap returns exn a))
  ∧ fst (make_known_arity_apply_widget env ap returns exn a)
    = Node_made (Pos.succ (Pos.succ (acc_next a)))
  ∧ acc_next (snd (make_known_arity_apply_widget env ap returns exn a))
    = Pos.succ (Pos.succ (Pos.succ (acc_next a)))
  ∧ acc_code_deps (snd (make_known_arity_apply_widget env ap returns exn a))
    = acc_code_deps a
  ∧ acc_apply_deps (snd (make_known_arity_apply_widget env ap returns exn a))
    = acc_apply_deps a
  ∧ acc_closure_deps
      (snd (make_known_arity_apply_widget env ap returns exn a))
    = acc_closure_deps a
  ∧ (∀ fct x,
       fct ∈ acc_facts (snd (make_known_arity_apply_widget env ap returns exn
                               a)) ->
       x ∈ into_nodes fct ->
       fct ∈ acc_facts a
       ∨ made_lt x (Pos.succ (Pos.succ (acc_next a))))
  ∧ (∀ w, widget (snd (make_known_arity_apply_widget env ap returns exn a))
            w ->
       widget a w ∨ w = Node_made (acc_next a)).
Proof.
  intros Hinv Hgood. unfold make_known_arity_apply_widget.
  cbn [fresh]. cbv beta iota zeta. cbn [fst snd acc_next].
  destruct (note_simples_fields (ap_args ap)
              {| acc_next := Pos.succ (Pos.succ (Pos.succ (acc_next a)));
                 acc_facts := acc_facts a;
                 acc_code_deps := acc_code_deps a;
                 acc_apply_deps := acc_apply_deps a;
                 acc_closure_deps := acc_closure_deps a;
                 acc_symbols := acc_symbols a |})
    as (N1 & N2 & N3 & N4 & N5).
  cbn [acc_next acc_facts acc_code_deps acc_apply_deps acc_closure_deps]
    in N1, N2, N3, N4, N5.
  set (b := note_simples _ _) in *. clearbody b.
  assert (Hlt : ∀ x, x ∈ exn :: returns -> made_lt x (acc_next a))
    by (intros x Hx; exact (proj1 (Hgood x Hx))).
  assert (Hwb : ∀ x, widget b x -> widget a x)
    by (intros x Hx; unfold widget in Hx |- *; rewrite N2 in Hx; exact Hx).
  assert (Hgb : ∀ x, x ∈ exn :: returns -> good b x).
  { intros x Hx. destruct (Hgood x Hx) as [H1 H2]. split.
    - rewrite N1. apply (made_lt_mono _ _ _ H1). lia.
    - intros Hw. exact (H2 (Hwb _ Hw)). }
  assert (Hgc : good b (Node_made (Pos.succ (acc_next a)))).
  { split.
    - intros k Hk. injection Hk as <-. rewrite N1. lia.
    - intros Hw. specialize (wi_lt a Hinv _ (Hwb _ Hw) _ eq_refl). lia. }
  assert (Hinvb : winv b).
  { apply (ext_close a b Hinv). apply ext_same; auto. rewrite N1. lia. }
  set (w := Node_made (acc_next a)).
  set (called := Node_made (Pos.succ (acc_next a))) in *.
  set (an := Node_made (Pos.succ (Pos.succ (acc_next a)))).
  set (L1 := map (fun '(i, s) => Fact_argument (node_of_simple s) i w)
               (indexed (ap_args ap))
             ++ map (fun '(i, r) =>
                       Fact_accessor r (Field_return_of_call (Normal i)) w)
                  (indexed returns)
             ++ [Fact_accessor exn (Field_return_of_call Exn) w;
                 Fact_accessor called cid w; Fact_any_usage called]).
  (* What [L1] puts something into is [exn], a return or [called]. *)
  assert (HL1 : ∀ fct x, fct ∈ L1 -> x ∈ into_nodes fct ->
                  x ∈ exn :: returns ∨ x = called).
  { intros fct x H Hx. subst L1. into_split H; into_close H Hx.
    all: first
      [ match goal with
        | Hy : (_, ?r) ∈ indexed _ |- _ =>
          left; right; exact (indexed_in _ _ _ Hy)
        end
      | left; left; reflexivity
      | right; reflexivity ]. }
  (* Nothing puts anything into [w] in [b] or [L1]. *)
  assert (Hnone : ∀ fct, fct ∈ L1 ++ acc_facts b -> w ∉ into_nodes fct).
  { intros fct Hfct Hx. apply in_app_or in Hfct as [H | H].
    - destruct (HL1 _ _ H Hx) as [Hy | Hy].
      + specialize (Hlt _ Hy (acc_next a) eq_refl). lia.
      + unfold w, called in Hy. injection Hy as Hy. lia.
    - rewrite N2 in H. specialize (wi_into a Hinv _ _ H Hx _ eq_refl).
      lia. }
  destruct (winv_extend b (add_facts L1 b) (acc_next a) L1 Hinvb
              eq_refl (Pos.le_refl _) eq_refl eq_refl eq_refl)
    as [Hinvc _].
  - intros fct x H Hx. apply ok_good.
    destruct (HL1 _ _ H Hx) as [Hy | ->]; [ exact (Hgb _ Hy) | exact Hgc ].
  - intros x n H. subst L1. into_split H;
      repeat match goal with y : prod _ _ |- _ => destruct y end;
      discriminate.
  - intros c x H. subst L1. into_split H;
      repeat match goal with y : prod _ _ |- _ => destruct y end;
      try discriminate.
    injection H as <- <-. split; [ | split ].
    + exists (acc_next a). split; [ reflexivity | ]. rewrite N1. lia.
    + cbn [add_facts acc_facts]. apply in_or_app. left.
      apply in_or_app. right. apply in_or_app. right.
      right. right. left. reflexivity.
    + exists None. intros fct Hfct Hx. exfalso.
      exact (Hnone fct Hfct Hx).
  - intros f i x H. subst L1. into_split H;
      repeat match goal with y : prod _ _ |- _ => destruct y end;
      try discriminate.
    injection H as _ _ <-. exists called. cbn [add_facts acc_facts].
    apply in_or_app. left. apply in_or_app. right. apply in_or_app. right.
    right. left. reflexivity.
  - intros id cd x Hin Hx. rewrite N3 in Hin.
    exact (proj1 (wi_code_deps a Hinv _ _ _ Hin Hx)).
  - intros d Hin. rewrite N4 in Hin.
    exact (proj1 (wi_apply_deps a Hinv _ Hin)).
  - intros d Hin. rewrite N5 in Hin.
    exact (proj1 (wi_closure_deps a Hinv _ Hin)).
  - destruct (cond_alias_kind env an w (add_facts L1 b)) as (fct & -> & Hk).
    destruct (winv_add_alias_witness _ fct w an Hinvc Hk) as [Hinvd _].
    + exact Hnone.
    + intros k Hk'. injection Hk' as <-. cbn. rewrite N1. lia.
    + cbn [add_fact add_facts acc_next acc_facts acc_code_deps acc_apply_deps
        acc_closure_deps fst snd].
      split; [ exact Hinvd | ].
      split; [ reflexivity | ].
      split; [ exact N1 | ].
      split; [ exact N3 | ].
      split; [ exact N4 | ].
      split; [ exact N5 | ].
      split.
      * intros f' x Hf' Hx. destruct Hf' as [<- | Hf'].
        { right. destruct Hk as [-> | [i ->]]; cbn in Hx;
            destruct Hx as [<- | []]; intros k Hk'; injection Hk' as <-;
            lia. }
        cbn [app] in Hf'. apply in_app_or in Hf' as [H | H];
          [ | left; rewrite <- N2; exact H ].
        right. destruct (HL1 _ _ H Hx) as [Hy | ->].
        { apply (made_lt_mono _ _ _ (Hlt _ Hy)). lia. }
        { intros k Hk'. injection Hk' as <-. lia. }
      * intros x Hx.
        destruct Hx as [[n Hin] | [c Hin]]; destruct Hin as [Hin | Hin];
          try (destruct Hk as [Hk' | [i Hk']]; rewrite Hk' in Hin;
               discriminate Hin);
          cbn [app] in Hin; apply in_app_or in Hin as [H | H].
        { subst L1. into_split H;
            repeat match goal with y : prod _ _ |- _ => destruct y end;
            discriminate. }
        { left. left. exists n. rewrite <- N2. exact H. }
        { right. subst L1. into_split H;
            repeat match goal with y : prod _ _ |- _ => destruct y end;
            try discriminate.
          injection H as _ <-. reflexivity. }
        { left. right. exists c. rewrite <- N2. exact H. }
Qed.

(* What the deps of a call of unknown arity put something into: [exn],
   [called], a return, a node made from [p] to [q], or one of [tws], read
   off a node with the field of unknown arity; they read [called] off the
   witnesses [ws], and give them arguments. *)
Definition chain_ok (exn called : node) (returns ws tws : list node)
    (p q : positive) (fct : fact) : Prop :=
  (∀ w n, fct <> Fact_accessor w known n)
  ∧ (∀ c w, fct = Fact_accessor c cid w -> c = called ∧ w ∈ ws)
  ∧ (∀ f i w, fct = Fact_argument f i w -> w ∈ ws)
  ∧ ∀ x, x ∈ into_nodes fct ->
      x ∈ exn :: called :: returns
      ∨ (∃ k, x = Node_made k ∧ (p <= k)%positive ∧ (k < q)%positive)
      ∨ (x ∈ tws ∧ ∃ v, fct = Fact_accessor x unknown v).

Lemma chain_ok_mono (exn called : node) (returns ws ws' tws tws' : list node)
    (p p' q q' : positive) (fct : fact) :
  incl ws ws' -> incl tws tws' -> (p' <= p)%positive -> (q <= q')%positive ->
  chain_ok exn called returns ws tws p q fct ->
  chain_ok exn called returns ws' tws' p' q' fct.
Proof.
  intros Hw Ht Hp Hq (H1 & H2 & H3 & H4).
  split; [ exact H1 | split; [ | split ] ].
  - intros c w E. destruct (H2 c w E) as [Hc Hw'].
    split; [ exact Hc | exact (Hw _ Hw') ].
  - intros f i w E. exact (Hw _ (H3 f i w E)).
  - intros x Hx. destruct (H4 x Hx) as [H | [(k & -> & H5 & H6) | [H5 H6]]].
    + left. exact H.
    + right. left. exists k. split; [ reflexivity | lia ].
    + right. right. split; [ exact (Ht _ H5) | exact H6 ].
Qed.

Ltac chain_fact_tac :=
  refine (conj _ (conj _ (conj _ _)));
  try (intros ? ? E; discriminate E);
  try (intros ? ? ? E; discriminate E);
  try (intros ? ? E; injection E as <- <-;
       split; [ reflexivity | left; reflexivity ]);
  try (intros ? ? ? E; injection E as _ _ <-; left; reflexivity).

Lemma chain_facts (returns : list node) (exn called : node)
    (aw : list (list simple * node)) (a : acc) :
  ∃ L, acc_facts (unknown_arity_apply_deps returns exn called aw a)
       = L ++ acc_facts a
    ∧ (∀ fct, fct ∈ L ->
         chain_ok exn called returns (map snd aw) (tl (map snd aw))
           (acc_next a)
           (acc_next (unknown_arity_apply_deps returns exn called aw a))
           fct)
    ∧ (∀ g w, (g, w) ∈ aw -> Fact_accessor called cid w ∈ L)
    ∧ (acc_next a
       <= acc_next (unknown_arity_apply_deps returns exn called aw a))%positive
    ∧ acc_code_deps (unknown_arity_apply_deps returns exn called aw a)
      = acc_code_deps a
    ∧ acc_apply_deps (unknown_arity_apply_deps returns exn called aw a)
      = acc_apply_deps a
    ∧ acc_closure_deps (unknown_arity_apply_deps returns exn called aw a)
      = acc_closure_deps a.
Proof.
  revert a. induction aw as [ | [first w] rest IH]; intros a;
    cbn [unknown_arity_apply_deps].
  { exists []. split; [ reflexivity | ]. split; [ intros fct [] | ].
    split; [ intros g w [] | ]. split; [ lia | ]. auto. }
  set (L1 := map (fun '(i, s) => Fact_argument (node_of_simple s) i w)
               (indexed first)
             ++ [Fact_accessor exn (Field_return_of_call Exn) w;
                 Fact_accessor called Field_code_id_of_call_witness w]).
  assert (HL1 : ∀ fct, fct ∈ L1 -> ∀ tws p q,
            chain_ok exn called returns (map snd ((first, w) :: rest)) tws
              p q fct).
  { intros fct H tws p q. subst L1. into_split H;
      repeat match goal with y : prod _ _ |- _ => destruct y end; subst;
      chain_fact_tac.
    all: intros x Hx; cbn [into_nodes In] in Hx; try contradiction;
      destruct Hx as [<- | []]; left;
      first [ left; reflexivity | right; left; reflexivity ]. }
  assert (Hc1 : Fact_accessor called cid w ∈ L1).
  { subst L1. apply in_or_app. right. right. left. reflexivity. }
  destruct rest as [ | [g nw] rest'].
  - set (Lr := map (fun '(i, r) =>
                      Fact_accessor r (Field_return_of_call (Normal i)) w)
                 (indexed returns)).
    exists (Lr ++ L1). cbn [add_facts acc_facts acc_next acc_code_deps
      acc_apply_deps acc_closure_deps].
    split; [ rewrite app_assoc; reflexivity | ].
    split; [ | split; [ | split; [ lia | auto ] ] ].
    + intros fct H.
      apply in_app_or in H as [H | H]; [ | exact (HL1 _ H _ _ _) ].
      subst Lr. into_split H;
        repeat match goal with y : prod _ _ |- _ => destruct y end; subst;
        chain_fact_tac.
      intros x Hx; cbn [into_nodes] in Hx; destruct Hx as [<- | []].
      left. right. right. eapply indexed_in. eassumption.
    + intros g' w' [Hgw | []]. injection Hgw as _ <-.
      apply in_or_app. right. exact Hc1.
  - cbn [fresh]. cbv beta iota zeta.
    match goal with
    | |- context [unknown_arity_apply_deps returns exn called ?l ?c] =>
      destruct (IH c) as (L' & Hf' & Hok' & Hc' & Hn' & Hd1 & Hd2 & Hd3);
      assert (Hn0 : acc_next c = Pos.succ (acc_next a)) by reflexivity
    end.
    pose (v := Node_made (acc_next a)).
    exists (L' ++ [Fact_accessor v (Field_return_of_call (Normal 0)) w;
               Fact_accessor nw unknown v] ++ L1).
    split; [ rewrite Hf'; cbn [add_facts acc_facts];
             rewrite <- !app_assoc; reflexivity | ].
    split; [ | split; [ | split; [ lia | ] ] ].
    + intros fct H. apply in_app_or in H as [H | H].
      * eapply chain_ok_mono; [ | | | | exact (Hok' _ H) ].
        -- intros y Hy. right. exact Hy.
        -- intros y Hy. right. exact Hy.
        -- lia.
        -- lia.
      * apply in_app_or in H as [H | H]; [ | exact (HL1 _ H _ _ _) ].
        destruct H as [<- | [<- | []]]; chain_fact_tac.
        { intros x Hx; cbn [into_nodes] in Hx; destruct Hx as [<- | []].
          right. left. exists (acc_next a). split; [ reflexivity | ].
          split; [ lia | ]. lia. }
        { intros x Hx; cbn [into_nodes] in Hx; destruct Hx as [<- | []].
          right. right. split; [ left; reflexivity | ].
          exists v. reflexivity. }
    + intros g' w' [Hgw | Hgw].
      * injection Hgw as _ <-. apply in_or_app. right. apply in_or_app.
        right. exact Hc1.
      * apply in_or_app. left. exact (Hc' _ _ Hgw).
    + rewrite Hd1, Hd2, Hd3. auto.
Qed.

Lemma in_tl_in {A : Type} (l : list A) (y : A) : y ∈ tl l -> y ∈ l.
Proof. destruct l as [ | x l]; [ intros [] | intros H; right; exact H ]. Qed.

(* The head of [fresh_list] is made first, and is none of the rest. *)
Lemma fresh_list_head (n : nat) (a : acc) (x : node) (xs : list node) :
  fst (fresh_list n a) = x :: xs ->
  x = Node_made (acc_next a) ∧ x ∉ xs.
Proof.
  destruct n as [ | n]; cbn [fresh_list]; [ discriminate | ].
  cbn [fresh]. cbv beta iota zeta.
  destruct (fresh_list_spec n
              {| acc_next := Pos.succ (acc_next a);
                 acc_facts := acc_facts a;
                 acc_code_deps := acc_code_deps a;
                 acc_apply_deps := acc_apply_deps a;
                 acc_closure_deps := acc_closure_deps a;
                 acc_symbols := acc_symbols a |})
    as (_ & _ & _ & _ & _ & H).
  destruct (fresh_list n _) as [ys b] eqn:E. cbn [fst] in *.
  intros Heq. injection Heq as <- <-. split; [ reflexivity | ].
  intros Hin. destruct (H _ Hin) as (m & Hm & H1 & _).
  injection Hm as Hm. subst m. cbn in H1. lia.
Qed.

Lemma in_tl_combine {A B : Type} (l1 : list A) (x : B) (l2 : list B)
    (y : B) :
  y ∈ tl (map snd (combine l1 (x :: l2))) -> y ∈ l2.
Proof.
  destruct l1 as [ | a l1]; cbn [combine map tl]; [ intros [] | ].
  intros H. apply in_map_iff in H. destruct H as [[u z] [<- H]].
  exact (in_combine_r _ _ _ _ H).
Qed.

Lemma in_map_snd_combine {A B : Type} (l1 : list A) (l2 : list B) (y : B) :
  y ∈ map snd (combine l1 l2) -> y ∈ l2.
Proof.
  intros H. apply in_map_iff in H. destruct H as [[u z] [<- H]].
  exact (in_combine_r _ _ _ _ H).
Qed.

(* The call of unknown arity makes its call witnesses and its widget. *)
Lemma winv_make_unknown (env : traverse_env) (ap : apply_expr)
    (returns : list node) (exn : node) (a : acc) :
  winv a -> (∀ x, x ∈ exn :: returns -> good a x) ->
  winv (snd (make_unknown_arity_apply_widget env ap returns exn a))
  ∧ grows a (snd (make_unknown_arity_apply_widget env ap returns exn a))
  ∧ good (snd (make_unknown_arity_apply_widget env ap returns exn a))
      (fst (make_unknown_arity_apply_widget env ap returns exn a)).
Proof.
  intros Hinv Hgood. unfold make_unknown_arity_apply_widget.
  destruct (winv_fresh a Hinv) as (Hinv1 & Hgc & Hg1).
  destruct (fresh a) as [called a1] eqn:E1. cbn [fst snd] in *.
  unfold fresh in E1. injection E1 as Ecalled Ea1.
  cbv beta iota zeta.
  assert (Hn1 : acc_next a1 = Pos.succ (acc_next a)) by (subst a1; reflexivity).
  assert (Hf1 : acc_facts a1 = acc_facts a) by (subst a1; reflexivity).
  set (a2 := add_fact (Fact_any_usage called) a1).
  assert (H2 : winv a2 ∧ grows a1 a2).
  { apply (ext_close a1); [ exact Hinv1 | ].
    apply ext_add_fact; [ intros y [] | nm ]. }
  destruct H2 as [Hinv2 Hg2].
  assert (Hn2 : acc_next a2 = Pos.succ (acc_next a)) by exact Hn1.
  assert (Hw2 : ∀ x, widget a2 x -> widget a x).
  { intros x Hx. apply (widget_app [Fact_any_usage called] a a2);
      [ cbn; rewrite Hf1; reflexivity | | exact Hx ].
    intros f [<- | []]. exact I. }
  set (groups := at_least_one_group _).
  destruct (fresh_list_spec (length groups) a2)
    as (F1 & F2 & F3 & F4 & F5 & F6).
  pose proof (fresh_list_head (length groups) a2) as Fh.
  destruct (fresh_list (length groups) a2) as [ws a3] eqn:E3.
  cbn [fst snd] in *.
  destruct (note_simples_fields (ap_args ap) a3) as (N1 & N2 & N3 & N4 & N5).
  set (a4 := note_simples (ap_args ap) a3) in *. clearbody a4.
  assert (Hinv4 : winv a4 ∧ grows a2 a4).
  { apply (ext_close a2); [ exact Hinv2 | ].
    apply ext_same; try congruence. all: rewrite N1; exact F5. }
  destruct Hinv4 as [Hinv4 Hg4].
  assert (Hw4 : ∀ x, widget a4 x -> widget a x).
  { intros x Hx. apply Hw2. unfold widget in Hx |- *.
    rewrite N2, F1 in Hx. exact Hx. }
  assert (Hf4 : acc_facts a4 = Fact_any_usage called :: acc_facts a).
  { rewrite N2, F1. cbn. rewrite Hf1. reflexivity. }
  (* The witnesses are made from [acc_next a2] on. *)
  assert (Hws : ∀ y, y ∈ ws -> ∃ m, y = Node_made m
                  ∧ (Pos.succ (acc_next a) <= m)%positive
                  ∧ (m < acc_next a4)%positive).
  { intros y Hy. destruct (F6 y Hy) as (m & -> & H1 & H2). exists m.
    split; [ reflexivity | ]. cbn [a2 add_fact add_facts acc_next] in H1.
    rewrite Hn1 in H1. rewrite N1. split; lia. }
  assert (Hgood4 : ∀ x, x ∈ exn :: returns -> good a4 x).
  { intros x Hx. destruct (Hgood x Hx) as [H1 H2]. split.
    - apply (made_lt_mono _ _ _ H1). rewrite N1. lia.
    - intros H. exact (H2 (Hw4 _ H)). }
  assert (Hgc4 : good a4 called).
  { split.
    - intros k Hk. rewrite <- Ecalled in Hk. injection Hk as <-.
      rewrite N1. lia.
    - intros H. specialize (wi_lt a Hinv _ (Hw4 _ H)).
      rewrite <- Ecalled. intros H'. specialize (H' _ eq_refl). lia. }
  destruct (chain_facts returns exn called (combine groups ws) a4)
    as (L & HfL & Hok & Hcid & Hn5 & Hd1 & Hd2 & Hd3).
  set (a5 := unknown_arity_apply_deps returns exn called (combine groups ws)
               a4) in *.
  (* Nothing puts anything into a witness before the deps, and they read it
     off a node with the field of unknown arity only. *)
  assert (Hold : ∀ fct y, fct ∈ acc_facts a4 -> y ∈ ws ->
                   y ∉ into_nodes fct).
  { intros fct y Hfct Hy Hx. rewrite Hf4 in Hfct.
    destruct Hfct as [<- | Hfct]; [ destruct Hx | ].
    destruct (Hws y Hy) as (m & -> & H1 & _).
    specialize (wi_into a Hinv _ _ Hfct Hx m eq_refl). lia. }
  assert (HL : ∀ fct y, fct ∈ L -> y ∈ ws -> y ∈ into_nodes fct ->
                 y ∈ tl (map snd (combine groups ws))
                 ∧ ∃ v, fct = Fact_accessor y unknown v).
  { intros fct y Hfct Hy Hx. destruct (Hws y Hy) as (m & -> & H1 & H2).
    destruct (proj2 (proj2 (proj2 (Hok _ Hfct))) _ Hx)
      as [H | [(k & Hk & H3 & _) | H]]; [ | | exact H ].
    - exfalso. destruct H as [H | [H | H]].
      + pose proof (Hgood exn (or_introl eq_refl)) as [H' _].
        rewrite H in H'. specialize (H' m eq_refl). lia.
      + rewrite <- Ecalled in H. injection H as H. lia.
      + pose proof (Hgood _ (or_intror H)) as [H' _].
        specialize (H' m eq_refl). lia.
    - injection Hk as ->. lia. }
  destruct (winv_extend a4 a5 (Pos.succ (acc_next a)) L Hinv4 HfL Hn5 Hd1 Hd2
              Hd3) as [Hinv5 Hwid5].
  - intros fct x Hfct Hx.
    destruct (proj2 (proj2 (proj2 (Hok _ Hfct))) _ Hx)
      as [H | [(k & -> & H3 & H4) | [H _]]].
    + apply ok_good. destruct H as [<- | [<- | H]];
        [ exact (Hgood4 _ (or_introl eq_refl)) | exact Hgc4
        | exact (Hgood4 _ (or_intror H)) ].
    + apply ok_made; assumption.
    + apply ok_good.
      pose proof (in_map_snd_combine _ _ _ (in_tl_in _ _ H)) as Hy.
      destruct (Hws x Hy) as (m & -> & H1 & H2). split.
      * intros k Hk. injection Hk as <-. exact H2.
      * intros Hw. specialize (wi_lt a Hinv _ (Hw4 _ Hw) m eq_refl). lia.
  - intros x n Hfct. exact (proj1 (Hok _ Hfct) x n eq_refl).
  - intros c y Hfct.
    destruct (proj1 (proj2 (Hok _ Hfct)) c y eq_refl) as [-> Hy].
    pose proof (in_map_snd_combine _ _ _ Hy) as Hy'.
    split; [ | split ].
    + destruct (Hws y Hy') as (m & -> & H1 & H2). exists m. auto.
    + rewrite HfL. apply in_or_app. right. rewrite Hf4. left. reflexivity.
    + exists None. intros fct Hf Hx. rewrite HfL in Hf.
      apply in_app_or in Hf as [Hf | Hf].
      * destruct (HL _ _ Hf Hy' Hx) as [_ [v ->]]. exists v. reflexivity.
      * destruct (Hold _ _ Hf Hy' Hx).
  - intros f i y Hfct.
    pose proof (proj1 (proj2 (proj2 (Hok _ Hfct))) f i y eq_refl) as Hy.
    apply in_map_iff in Hy. destruct Hy as [[g y'] [Hy Hgy]].
    cbn [snd] in Hy. subst y'. exists called. rewrite HfL.
    apply in_or_app. left. exact (Hcid _ _ Hgy).
  - intros id cd x Hin Hx. destruct (wi_code_deps a Hinv id cd x) as [H _].
    + rewrite N3, F2 in Hin. subst a1. exact Hin.
    + exact Hx.
    + apply (made_lt_mono _ _ _ H). lia.
  - intros d Hin. destruct (wi_apply_deps a Hinv d) as [H _].
    + rewrite N4, F3 in Hin. subst a1. exact Hin.
    + apply (made_lt_mono _ _ _ H). lia.
  - intros d Hin. destruct (wi_closure_deps a Hinv d) as [H _].
    + rewrite N5, F4 in Hin. subst a1. exact Hin.
    + apply (made_lt_mono _ _ _ H). lia.
  - assert (Hg5 : grows a a5).
    { split; [ rewrite <- Hn5, N1; lia | ].
      intros x Hx. destruct (Hwid5 x Hx) as [H | (k & -> & H)].
      - left. exact (Hw4 _ H).
      - right. exists k. split; [ reflexivity | lia ]. }
    destruct (winv_fresh a5 Hinv5) as (Hinv6 & Hgan & Hg6).
    destruct (fresh a5) as [an a6] eqn:E6. cbn [fst snd] in *.
    assert (Hf6 : acc_facts a6 = acc_facts a5).
    { unfold fresh in E6. injection E6 as _ <-. reflexivity. }
    assert (Hn6 : acc_next a6 = Pos.succ (acc_next a5)).
    { unfold fresh in E6. injection E6 as _ <-. reflexivity. }
    destruct ws as [ | first rest]; cbn [fst snd].
    + split; [ exact Hinv6 | split; [ exact (grows_trans _ _ _ Hg5 Hg6) | ] ].
      exact Hgan.
    + destruct (cond_alias_kind env an first a6) as (fct & -> & Hk).
      destruct (Fh first rest eq_refl) as [Efirst Hnot].
      destruct (winv_add_alias_witness a6 fct first an Hinv6 Hk)
        as [Hinv7 Hg7].
      * intros fct' Hf' Hx. rewrite Hf6, HfL in Hf'.
        apply in_app_or in Hf' as [Hf' | Hf'].
        -- destruct (HL _ _ Hf' (or_introl eq_refl) Hx) as [Ht _].
           destruct groups as [ | g0 groups']; [ destruct Ht | ].
           exact (Hnot (in_tl_combine _ _ _ _ Ht)).
        -- exact (Hold _ _ Hf' (or_introl eq_refl) Hx).
      * destruct (Hws first (or_introl eq_refl)) as (m & -> & _ & H2).
        intros k Hk'. injection Hk' as <-. rewrite Hn6. lia.
      * split; [ exact Hinv7 | split ].
        -- exact (grows_trans _ _ _ Hg5 (grows_trans _ _ _ Hg6 Hg7)).
        -- exact (good_grows _ _ _ Hg7 Hgan).
Qed.

(* The steps that make a widget: the calls, with [Auto]. *)
Lemma tstep_call_kind (env : traverse_env) (ap : apply_expr)
    (exn_arg : node) (return_args : list node) (a : acc) :
  env_should_preserve_direct_calls env = Preserve_auto ->
  winv a -> (∀ x, x ∈ exn_arg :: return_args -> good a x) ->
  winv (traverse_call_kind env ap exn_arg return_args a)
  ∧ grows a (traverse_call_kind env ap exn_arg return_args a).
Proof.
  intros Hpres Hinv Hgood. unfold traverse_call_kind. cbv zeta.
  destruct (note_simple_fields (ap_callee ap) a) as (N1 & N2 & N3 & N4 & N5).
  pose proof (ext_note_simple a (ap_callee ap) a) as H1.
  set (a1 := note_simple (ap_callee ap) a) in *. clearbody a1.
  set (closure := node_of_simple (ap_callee ap)).
  destruct (ext_close a a1 Hinv H1) as [Hinv1 Hg1].
  assert (Hgood1 : ∀ x, x ∈ exn_arg :: return_args -> good a1 x)
    by (intros x Hx; exact (good_grows _ _ _ Hg1 (Hgood x Hx))).
  (* The known part, common to the two calls of known arity. *)
  assert (Hknown : ∀ a2 : acc,
     winv a2 ->
     acc_next a2 = Pos.succ (Pos.succ (Pos.succ (acc_next a1))) ->
     acc_code_deps a2 = acc_code_deps a1 ->
     acc_apply_deps a2 = acc_apply_deps a1 ->
     acc_closure_deps a2 = acc_closure_deps a1 ->
     (∀ fct x, fct ∈ acc_facts a2 -> x ∈ into_nodes fct ->
        fct ∈ acc_facts a1
        ∨ made_lt x (Pos.succ (Pos.succ (acc_next a1)))) ->
     (∀ w, widget a2 w -> widget a1 w ∨ w = Node_made (acc_next a1)) ->
     winv (add_fact (Fact_accessor (Node_made (Pos.succ (Pos.succ
             (acc_next a1)))) known closure) a2)
     ∧ grows a (add_fact (Fact_accessor (Node_made (Pos.succ (Pos.succ
                  (acc_next a1)))) known closure) a2)).
  { intros a2 Hinv2 Hn Hc Hap Hcl Hf Hw2.
    set (p := Pos.succ (Pos.succ (acc_next a1))) in *.
    assert (Hlt1 : ∀ x, made_lt x (acc_next a1) -> made_lt x p).
    { intros x Hx. apply (made_lt_mono _ _ _ Hx). subst p. lia. }
    split.
    - apply winv_add_widget;
        [ exact Hinv2 | rewrite Hn; subst p; lia | | | | | ].
      + intros fct x Hfct Hx. destruct (Hf _ _ Hfct Hx) as [H | H];
          [ | exact H ].
        apply Hlt1. exact (wi_into a1 Hinv1 _ _ H Hx).
      + intros w Hw. destruct (Hw2 w Hw) as [H | ->].
        * apply Hlt1. exact (wi_lt a1 Hinv1 w H).
        * intros k Hk. injection Hk as <-. subst p. lia.
      + intros i cd x Hin Hx. rewrite Hc in Hin. apply Hlt1.
        exact (proj1 (wi_code_deps a1 Hinv1 _ _ _ Hin Hx)).
      + intros d Hin. rewrite Hap in Hin. apply Hlt1.
        exact (proj1 (wi_apply_deps a1 Hinv1 _ Hin)).
      + intros d Hin. rewrite Hcl in Hin. apply Hlt1.
        exact (proj1 (wi_closure_deps a1 Hinv1 _ Hin)).
    - destruct Hg1 as [Hn1 Hw1]. split; [ cbn; rewrite Hn; lia | ].
      intros w [[m [Hm | Hm]] | [c [Hm | Hm]]].
      + injection Hm as <- _. right. exists p. split; [ reflexivity | ].
        subst p. lia.
      + destruct (Hw2 w (or_introl (ex_intro _ m Hm))) as [H | ->];
          [ exact (Hw1 w H) | ].
        right. exists (acc_next a1). split; [ reflexivity | lia ].
      + discriminate Hm.
      + destruct (Hw2 w (or_intror (ex_intro _ c Hm))) as [H | ->];
          [ exact (Hw1 w H) | ].
        right. exists (acc_next a1). split; [ reflexivity | lia ]. }
  destruct (ap_call_kind ap) as [id | | code_ids].
  - destruct (winv_make_known env ap return_args exn_arg a1 Hinv1 Hgood1)
      as (Hinv2 & Hcw & Hn & Hc & Hap & Hcl & Hf & Hw2).
    destruct (make_known_arity_apply_widget env ap return_args exn_arg a1)
      as [cw a2] eqn:E. cbn [fst snd] in *. subst cw.
    cbv beta iota zeta. rewrite Hpres.
    destruct (Hknown a2 Hinv2 Hn Hc Hap Hcl Hf Hw2) as [Hinv3 Hg3].
    set (p := Pos.succ (Pos.succ (acc_next a1))) in *.
    set (a3 := add_fact (Fact_accessor (Node_made p) known closure) a2)
      in *.
    unfold add_apply.
    destruct (winv_fresh a3 Hinv3) as (Hinvb1 & Hcif & Hgb1).
    destruct (fresh a3) as [cif b1] eqn:Eb1. cbn [fst snd] in *.
    assert (Hfb1 : acc_facts b1 = acc_facts a3).
    { unfold fresh in Eb1. injection Eb1 as _ <-. reflexivity. }
    destruct (winv_fresh b1 Hinvb1) as (Hinvb2 & Hwif & Hgb2).
    destruct (fresh b1) as [wif b2] eqn:Eb2. cbn [fst snd] in *.
    assert (Hfb2 : acc_facts b2 = acc_facts b1).
    { unfold fresh in Eb2. injection Eb2 as _ <-. reflexivity. }
    cbv beta iota zeta.
    destruct (winv_add_allowed b2
                [Fact_alias_if_any_source closure cif closure;
                 Fact_alias_if_any_source closure (Node_made p) wif])
      as [Hinvb3 Hgb3]; [ exact Hinvb2 | | no_widget | ].
    { intros fct x H Hx. into_split H; into_close H Hx.
      - left. exact (good_grows _ _ _ Hgb2 Hcif).
      - right. exists closure. split; [ | reflexivity ].
        rewrite Hfb2, Hfb1. left. reflexivity. }
    destruct (winv_push_apply_dep
                (add_facts
                   [Fact_alias_if_any_source closure cif closure;
                    Fact_alias_if_any_source closure (Node_made p) wif] b2)
                {| ad_function_containing_apply_expr :=
                     env_current_code_id env;
                   ad_apply_code_id := id;
                   ad_apply_closure := cif;
                   ad_apply_call_witness := wif |})
      as [Hinv4 Hg4]; [ exact Hinvb3 | cbn; exact (good_grows _ _ _ Hgb3 Hwif)
                      | ].
    split; [ exact Hinv4 | ].
    apply (grows_trans _ _ _ Hg3). apply (grows_trans _ _ _ Hgb1).
    apply (grows_trans _ _ _ Hgb2). apply (grows_trans _ _ _ Hgb3).
    exact Hg4.
  - destruct (winv_make_unknown env ap return_args exn_arg a1 Hinv1 Hgood1)
      as (Hinv2 & Hg2 & Hcw).
    destruct (make_unknown_arity_apply_widget env ap return_args exn_arg a1)
      as [cw a2] eqn:E. cbn [fst snd] in *. cbv beta iota.
    destruct (ext_close a2 (add_fact (Fact_accessor cw unknown closure) a2)
                Hinv2) as [Hinv3 Hg3].
    { apply ext_add_fact; [ intros x [<- | []]; apply ok_good; exact Hcw
                          | nm ]. }
    split; [ exact Hinv3 | ].
    exact (grows_trans _ _ _ Hg1 (grows_trans _ _ _ Hg2 Hg3)).
  - destruct (winv_make_known env ap return_args exn_arg a1 Hinv1 Hgood1)
      as (Hinv2 & Hcw & Hn & Hc & Hap & Hcl & Hf & Hw2).
    destruct (make_known_arity_apply_widget env ap return_args exn_arg a1)
      as [cw a2] eqn:E. cbn [fst snd] in *. subst cw.
    cbv beta iota zeta.
    exact (Hknown a2 Hinv2 Hn Hc Hap Hcl Hf Hw2).
Qed.

Lemma tstep_traverse_apply (env : traverse_env) (ap : apply_expr) (a : acc) :
  env_should_preserve_direct_calls env = Preserve_auto ->
  tstep env a (traverse_apply env ap a).
Proof.
  intros Hpres Hinv Henv. unfold traverse_apply.
  destruct (ext_find_cont a env (ap_continuation ap)
              (length (unarize (ap_return_arity ap))) a Henv)
    as [H1 H1o]; [ lia | ].
  destruct (find_cont env (ap_continuation ap) _ a) as [rets b1] eqn:E1.
  cbn [fst snd] in *. cbv beta iota.
  destruct (ext_find_cont a env (ap_exn_continuation ap)
              (S (length (ap_exn_extra_args ap))) b1 Henv)
    as [H2 H2o]; [ nexts; lia | ].
  destruct (find_cont env (ap_exn_continuation ap) _ b1) as [eps b2] eqn:E2.
  cbn [fst snd] in *. cbv beta iota.
  assert (Hpre : ∀ (exn_arg : node) (b3 : acc),
            ext a b2 b3 -> ok_node a b3 exn_arg ->
            winv (traverse_call_kind env ap exn_arg rets b3)
            ∧ grows a (traverse_call_kind env ap exn_arg rets b3)).
  { intros exn_arg b3 H3 Hex.
    assert (H03 : ext a a b3)
      by exact (ext_trans _ _ _ _ (ext_trans _ _ _ _ H1 H2) H3).
    destruct (ext_close a b3 Hinv H03) as [Hinv3 Hg3].
    destruct (tstep_call_kind env ap exn_arg rets b3 Hpres Hinv3)
      as [Hinv4 Hg4].
    - intros x [<- | Hx]; apply (ok_close a); try assumption.
      pose proof (H1o x Hx). nexts. eapply ok_node_mono; [ | eassumption ].
      lia.
    - split; [ exact Hinv4 | exact (grows_trans _ _ _ Hg3 Hg4) ]. }
  destruct eps as [ | ep extra].
  - destruct (fresh b2) as [x b3] eqn:E3. cbv beta iota.
    destruct (fresh_spec a b2 x b3 E3) as (_ & _ & He & Ho);
      [ nexts; lia | ].
    exact (Hpre x b3 He Ho).
  - cbv zeta beta iota.
    pose proof (ext_note_simples a (exn_extra_simples ap) b2) as H3.
    destruct (note_simples_fields (exn_extra_simples ap) b2) as (N1 & _).
    set (b3 := note_simples _ b2) in *. clearbody b3.
    apply Hpre.
    + apply (ext_trans _ _ _ _ H3). apply ext_add_facts; [ | no_widget ].
      intros fct y H Hy. into_split H; into_close H Hy.
      match goal with
      | Hc : (?p, ?s) ∈ combine extra _ |- _ =>
        pose proof (H2o p (or_intror (in_combine_l _ _ _ _ Hc)))
      end.
      mono.
    + pose proof (H2o ep (or_introl eq_refl)). mono.
Qed.

Lemma ext_apply_cont_deps (a0 : acc) (env : traverse_env) (ac : apply_cont)
    (a : acc) :
  env_good env a0 -> (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (apply_cont_deps env ac a).
Proof.
  intros Henv Hle. unfold apply_cont_deps. cbv zeta.
  destruct (ext_find_cont a0 env (ac_continuation ac) (length (ac_args ac)) a
              Henv Hle) as [H1 H1o].
  destruct (find_cont env (ac_continuation ac) _ a) as [params b1] eqn:E1.
  cbn [fst snd] in *. cbv beta iota zeta.
  pose proof (ext_note_simples a0 (ac_args ac) b1) as H2.
  apply (ext_trans _ _ _ _ H1). apply (ext_trans _ _ _ _ H2).
  apply ext_add_facts; [ | no_widget ].
  intros fct y H Hy. into_split H; into_close H Hy.
  match goal with
  | Hc : (?p, ?s) ∈ combine params _ |- _ =>
    pose proof (H1o p (in_combine_l _ _ _ _ Hc))
  end.
  mono.
Qed.

Lemma ext_traverse_switch (a0 : acc) (env : traverse_env) (scrutinee : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  env_good env a0 -> (acc_next a0 <= acc_next a)%positive ->
  ext a0 a (traverse_switch env scrutinee arms a).
Proof.
  intros Henv Hle. unfold traverse_switch. cbv zeta.
  pose proof (ext_cond_any_usage a0 env scrutinee a) as H1.
  apply (ext_trans _ _ _ _ H1). apply ext_fold.
  intros [i ac] b _ Hb. apply ext_apply_cont_deps; [ exact Henv | ].
  pose proof (ext_next _ _ _ H1). lia.
Qed.

Lemma ext_exn_handler_deps (a0 : acc) (env : traverse_env)
    (h : continuation_handler) (a : acc) :
  ext a0 a (exn_handler_deps env h a).
Proof.
  unfold exn_handler_deps. destruct h as [[ | p ps] md body];
    [ apply ext_refl | ].
  destruct (hm_is_exn_handler md); [ | apply ext_refl ].
  match goal with
  | |- ext _ _ (cond_any_usage _ _ ?b) => apply (ext_trans _ _ b)
  end; [ | apply ext_cond_any_usage ].
  apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
  nm.
Qed.

(* ------------------------------------------------------------------------ *)
(* The traversal                                                            *)
(* ------------------------------------------------------------------------ *)

Lemma good_not_made (a : acc) (x : node) :
  winv a -> not_made x -> good a x.
Proof.
  intros Hinv Hx. split; [ intros k -> ; destruct (Hx k eq_refl) | ].
  intros Hw. destruct (wi_made a Hinv x Hw) as [k ->].
  exact (Hx k eq_refl).
Qed.

Lemma tstep_env (env env' : traverse_env) (a a' : acc) :
  (winv a -> env_good env a -> env_good env' a) ->
  tstep env' a a' -> tstep env a a'.
Proof. intros H H' Hinv Henv. exact (H' Hinv (H Hinv Henv)). Qed.

Lemma env_good_add_cont (env : traverse_env) (k : continuation)
    (params : list node) (a : acc) :
  env_good env a -> (∀ x, x ∈ params -> good a x) ->
  env_good (add_cont env k params) a.
Proof.
  intros Henv Hp k' params' x [Heq | Hin] Hx.
  - injection Heq as <- <-. exact (Hp x Hx).
  - exact (Henv _ _ _ Hin Hx).
Qed.

Lemma handler_params_good (a : acc) (h : continuation_handler) :
  winv a -> ∀ x, x ∈ handler_params h -> good a x.
Proof.
  intros Hinv x Hx. destruct h as [params md body]. cbn in Hx.
  apply in_map_iff in Hx. destruct Hx as [y [<- _]].
  apply good_not_made; [ exact Hinv | intros k; discriminate ].
Qed.

Lemma env_good_add_rec_conts (env : traverse_env)
    (handlers : list (continuation * continuation_handler)) (a : acc) :
  winv a -> env_good env a -> env_good (add_rec_conts env handlers) a.
Proof.
  intros Hinv Henv. unfold add_rec_conts.
  induction handlers as [ | [k h] handlers IH]; cbn [fold_right];
    [ exact Henv | ].
  apply env_good_add_cont; [ exact IH | ].
  apply handler_params_good. exact Hinv.
Qed.

Lemma preserve_add_rec_conts (env : traverse_env)
    (handlers : list (continuation * continuation_handler)) :
  env_should_preserve_direct_calls (add_rec_conts env handlers)
  = env_should_preserve_direct_calls env.
Proof.
  unfold add_rec_conts.
  induction handlers as [ | [k h] handlers IH]; cbn; [ reflexivity | ].
  exact IH.
Qed.

Lemma tstep_traverse :
  (∀ e env a, env_should_preserve_direct_calls env = Preserve_auto ->
     tstep env a (traverse env e a))
  ∧ (∀ h env a, env_should_preserve_direct_calls env = Preserve_auto ->
       tstep env a (traverse_handler env h a)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH env a Hpres. cbn [traverse].
    apply (tstep_trans _ _ (traverse_named env x d a)); [ | apply IH, Hpres ].
    apply tstep_ext. intros _ _. apply ext_traverse_named. lia.
  - intros bindings body IHc IH env a Hpres. cbn [traverse]. cbv zeta.
    eapply tstep_trans; [ | apply IH, Hpres ].
    eapply tstep_trans; [ | apply tstep_fold ].
    + eapply tstep_trans; [ | apply tstep_fold ].
      * apply tstep_fold. intros b a' _. apply tstep_ext. intros _ _.
        apply ext_prepare_binding. lia.
      * intros b a' _. apply tstep_ext. intros _ _.
        apply ext_traverse_static_binding.
    + intros [id c | id | s const] a' Hin; cbn [traverse_binding];
        [ | apply tstep_refl | apply tstep_refl ].
      destruct c as [params mc ret exn md cbody]. cbn [traverse_code].
      destruct (lookup id (acc_code_deps a')) as [cd | ] eqn:Ecd;
        [ | apply tstep_refl ].
      set (b := add_facts _ a').
      apply (tstep_trans _ _ b).
      * apply tstep_ext. intros _ _. apply ext_add_facts; [ | no_widget ].
        intros fct y H Hy. into_split H; into_close H Hy; ok_tac.
      * apply (tstep_env _ (code_env env id ret exn cd));
          [ | apply (IHc id (Code params mc ret exn md cbody) Hin); cbn;
              exact Hpres ].
        intros Hinvb _ k ps y Hk Hy.
        assert (Hin' : (id, cd) ∈ acc_code_deps b)
          by exact (FlambdaMapProofs.lookup_in _ _ _ Ecd).
        cbn [code_env env_conts] in Hk.
        destruct Hk as [Hk | [Hk | []]]; injection Hk as <- <-;
          apply (wi_code_deps b Hinvb id cd y Hin');
          cbn [code_dep_nodes];
          [ right; left; destruct Hy as [Hy | []]; exact Hy
          | right; right; exact Hy ].
  - intros k h body IHh IH env a Hpres. cbn [traverse]. cbv zeta.
    eapply tstep_trans; [ apply IHh, Hpres | ].
    eapply tstep_trans; [ apply tstep_ext; intros _ _;
                          apply ext_exn_handler_deps | ].
    apply (tstep_env _ (add_cont env k (handler_params h))); [ | apply IH;
      exact Hpres ].
    intros Hinv Henv. apply env_good_add_cont; [ exact Henv | ].
    apply handler_params_good. exact Hinv.
  - intros handlers body IHh IH env a Hpres. cbn [traverse]. cbv zeta.
    apply (tstep_env _ (add_rec_conts env handlers));
      [ intros Hinv Henv; apply env_good_add_rec_conts; assumption | ].
    eapply tstep_trans; [ | apply IH; rewrite preserve_add_rec_conts;
                            exact Hpres ].
    apply tstep_fold. intros [k h] a' Hin. apply (IHh k h Hin).
    rewrite preserve_add_rec_conts. exact Hpres.
  - intros ap env a Hpres. apply tstep_traverse_apply. exact Hpres.
  - intros ac env a Hpres. apply tstep_ext. intros _ Henv.
    apply ext_apply_cont_deps; [ exact Henv | lia ].
  - intros scrutinee arms env a Hpres. apply tstep_ext. intros _ Henv.
    apply ext_traverse_switch; [ exact Henv | lia ].
  - intros env a Hpres. apply tstep_refl.
  - intros params md handler IH env a Hpres. cbn [traverse_handler].
    apply IH. exact Hpres.
Qed.

(* ------------------------------------------------------------------------ *)
(* The unit                                                                 *)
(* ------------------------------------------------------------------------ *)

Lemma ext_resolve (a : acc) (unit_symbols : list symbol) :
  winv a -> ext a a (resolve_delayed_deps unit_symbols a).
Proof.
  intros Hinv. unfold resolve_delayed_deps. cbv zeta.
  assert (Hcd : ∀ id cd x, lookup id (acc_code_deps a) = Some cd ->
                  x ∈ code_dep_nodes cd -> ok_node a a x).
  { intros id cd x E Hx. apply ok_good.
    exact (wi_code_deps a Hinv id cd x (FlambdaMapProofs.lookup_in _ _ _ E)
             Hx). }
  set (b1 := add_facts _ a).
  assert (H1 : ext a a b1).
  { apply ext_add_facts.
    - intros fct y H Hy. apply in_flat_map in H. destruct H as [d [Hd H]].
      pose proof (ok_good a a _ (wi_apply_deps a Hinv d Hd)) as Hw.
      unfold apply_dep_facts, alias_for_caller in H.
      destruct (lookup (ad_apply_code_id d) (acc_code_deps a)) as [cd | ]
        eqn:E;
        destruct (ad_function_containing_apply_expr d);
        into_split H; into_close H Hy; try exact Hw; try ok_tac;
        apply (Hcd _ cd _ E); left; reflexivity.
    - intros fct H. apply in_flat_map in H. destruct H as [d [_ H]].
      unfold apply_dep_facts, alias_for_caller in H.
      destruct (lookup _ _); destruct (ad_function_containing_apply_expr d);
        into_split H; subst; nm. }
  assert (Hcl : ∀ d, d ∈ acc_closure_deps b1 ->
                  ok_node a a (cld_let_bound_name_of_the_closure d)).
  { intros d Hd. apply ok_good. exact (wi_closure_deps a Hinv d Hd). }
  set (b2 := List.fold_left _ (acc_closure_deps b1) b1).
  assert (H2 : ext a b1 b2).
  { apply ext_fold. intros d b Hd Hb. unfold add_closure_dep.
    pose proof (Hcl d Hd) as Hc.
    destruct (lookup (cld_closure_code_id d) (acc_code_deps a)) as [cd | ]
      eqn:E.
    - apply ext_add_facts; [ | no_widget ].
      intros fct y H Hy. into_split H; into_close H Hy;
        try (eapply ok_node_mono; [ | exact Hc ];
             cbn [b1 acc_next add_facts] in Hb; lia).
      all: eapply ok_node_mono; [ | apply (Hcd _ cd _ E); left; reflexivity ];
        cbn [b1 acc_next add_facts] in Hb; lia.
    - fresh_step a b w b' E' Hw'.
      cbv beta iota. apply (ext_trans _ _ _ _ He).
      apply ext_add_facts; [ | no_widget ].
      intros fct y H Hy. into_split H; into_close H Hy; try exact Ho.
      all: eapply ok_node_mono; [ | exact Hc ];
        cbn [b1 acc_next add_facts] in Hb; lia. }
  apply (ext_trans _ _ _ _ H1). apply (ext_trans _ _ _ _ H2).
  apply ext_add_facts; [ | no_widget ].
  intros fct y H Hy. into_split H; into_close H Hy; ok_tac.
Qed.

Lemma winv_empty : winv empty_acc.
Proof.
  constructor; cbn; try (intros; contradiction).
  all: intros w [[n []] | [c []]].
Qed.

Lemma winv_traverse_unit (u : unit_interface) (e : expr) :
  winv (traverse_unit_acc Auto u e).
Proof.
  unfold traverse_unit_acc. cbv zeta.
  set (a1 := add_fact (Fact_any_source Node_all_constants) empty_acc).
  assert (Hinv1 : winv a1).
  { apply (ext_close empty_acc); [ exact winv_empty | ].
    apply ext_add_fact; [ intros y [<- | []]; ok_tac | ].
    nm. }
  destruct (winv_fresh a1 Hinv1) as (Hinv2 & Hr & Hg2).
  destruct (fresh a1) as [r a2] eqn:E2. cbn [fst snd] in *.
  destruct (winv_fresh a2 Hinv2) as (Hinv3 & Hex & Hg3).
  destruct (fresh a2) as [ex a3] eqn:E3. cbn [fst snd] in *.
  cbv beta iota zeta.
  set (a4 := add_fact (Fact_any_usage ex) a3).
  assert (H4 : winv a4 ∧ grows a3 a4).
  { apply (ext_close a3); [ exact Hinv3 | ].
    apply ext_add_fact; [ intros y [] | nm ]. }
  destruct H4 as [Hinv4 Hg4].
  match goal with
  | |- winv (resolve_delayed_deps _ (add_fact _ (traverse ?env e a4))) =>
    set (env0 := env)
  end.
  assert (Henv : env_good env0 a4).
  { intros k ps x Hk Hx. cbn [env0 env_conts] in Hk.
    destruct Hk as [Hk | [Hk | []]]; injection Hk as <- <-;
      destruct Hx as [<- | []].
    - exact (good_grows _ _ _ Hg4 Hex).
    - exact (good_grows _ _ _ Hg4 (good_grows _ _ _ Hg3 Hr)). }
  destruct (proj1 tstep_traverse e env0 a4 eq_refl Hinv4 Henv)
    as [Hinv5 _].
  set (a5 := traverse env0 e a4) in *.
  assert (Hinv6 : winv (add_fact (Fact_any_usage r) a5)).
  { apply (ext_close a5); [ exact Hinv5 | ].
    apply ext_add_fact; [ intros y [] | nm ]. }
  apply (ext_close _ _ Hinv6). apply ext_resolve. exact Hinv6.
Qed.

Lemma facts_of_list_in {B : Type} (g : fact -> list B) (l : list fact)
    (y : B) :
  y ∈ flat_map g l -> ∃ fct, fct ∈ l ∧ y ∈ g fct.
Proof. intros H. apply in_flat_map in H. exact H. Qed.

End AutoWitnesses.

Import AutoWitnesses.

(* One conjunct of [witness_only_from] for a call witness [w] that the
   facts put something into only from [a] ([Hk]). *)
Ltac only_from_conj w Hk :=
  first
    [ lazymatch goal with
      | |- negb (mem_node w ?l) = true =>
        let Em := fresh "Em" in
        destruct (mem_node w l) eqn:Em; [ | reflexivity ];
        exfalso; apply mem_node_In in Em;
        cbn [f_any_source f_zero_alloc_source facts_of_list] in Em;
        first
          [ destruct Em
          | let fct := fresh "fct" in let Hf := fresh "Hf" in
            let Hy := fresh "Hy" in let H' := fresh "H" in
            destruct (facts_of_list_in _ _ _ Em) as [fct [Hf Hy]];
            destruct fct; cbn in Hy; try contradiction;
            destruct Hy as [Hy | []]; subst;
            destruct (Hk _ Hf (or_introl eq_refl)) as [H' | [? H']];
            discriminate H' ]
      end
    | let y := fresh "y" in let Hy := fresh "Hy" in
      let fct := fresh "fct" in let Hf := fresh "Hf" in
      let Hy' := fresh "Hy" in
      apply forallb_forall; intros y Hy;
      destruct (facts_of_list_in _ _ _ Hy) as [fct [Hf Hy']];
      destruct fct; cbn in Hy'; try contradiction;
      destruct Hy' as [<- | []]; cbv beta iota;
      repeat match goal with
      | |- context [node_eqb ?z w] =>
        let E := fresh "E" in
        destruct (node_eqb z w) eqn:E; [ apply node_eqb_eq in E; subst z | ]
      end; cbn [negb orb andb]; try reflexivity;
      let Hw := fresh "Hw" in let H' := fresh "H" in
      pose proof (Hk _ Hf) as Hw; cbn [into_nodes] in Hw;
      first
        [ destruct (Hw (or_introl eq_refl)) as [H' | [? H']];
          discriminate H'
        | destruct (Hw (or_intror (or_introl eq_refl))) as [H' | [? H']];
          discriminate H'
        | destruct (Hw (or_introl eq_refl)) as [H' | [? H']];
          try discriminate H'; injection H'; intros; subst;
          apply node_eqb_refl ] ].

(* In the facts of the traversal with [Auto], a call witness given an
   argument and aliased from a node [a] read off [n] with the field of
   known arity is put into by [a] alone, and is called. *)
Lemma witness_of_traversal (u : unit_interface) (e : expr) (f : node)
    (i : nat) (w a n : node) :
  (f, i, w) ∈ f_argument (traverse_unit Auto u e) ->
  (a, known, n) ∈ f_accessor (traverse_unit Auto u e) ->
  (w, a) ∈ f_alias (traverse_unit Auto u e)
  ∨ (∃ c, (c, w, a) ∈ f_propagate (traverse_unit Auto u e)) ->
  witness_only_from (traverse_unit Auto u e) w a = true
  ∧ witness_called (traverse_unit Auto u e) w = true.
Proof.
  pose proof (winv_traverse_unit u e) as Hinv.
  rewrite traverse_unit_acc_facts.
  set (a0 := traverse_unit_acc Auto u e) in *. clearbody a0.
  intros Harg _ Hal.
  destruct (facts_of_list_in _ _ _ Harg) as [fct [Hf H]].
  destruct fct; cbn in H; try contradiction.
  destruct H as [H | []]. injection H as -> -> ->.
  destruct (wi_args a0 Hinv _ _ _ Hf) as [c Hc].
  destruct (wi_witness a0 Hinv _ _ Hc) as [k Hk].
  assert (Hka : k = Some a).
  { destruct Hal as [Hal | [c' Hal]];
      destruct (facts_of_list_in _ _ _ Hal) as [fct [Hf' H]];
      destruct fct; cbn in H; try contradiction;
      destruct H as [H | []].
    - injection H as -> ->.
      specialize (Hk _ Hf' (or_introl eq_refl)).
      destruct k as [s | ]; cbn [into_kind] in Hk.
      + destruct Hk as [Hk | [j Hk]];
          [ injection Hk as ->; reflexivity | discriminate Hk ].
      + destruct Hk as [v Hk]. discriminate Hk.
    - injection H as -> -> ->.
      specialize (Hk _ Hf' (or_introl eq_refl)).
      destruct k as [s | ]; cbn [into_kind] in Hk.
      + destruct Hk as [Hk | [j Hk]];
          [ discriminate Hk | injection Hk as _ ->; reflexivity ].
      + destruct Hk as [v Hk]. discriminate Hk. }
  subst k. cbn [into_kind] in Hk.
  split.
  - unfold witness_only_from. repeat (apply andb_true_intro; split).
    all: only_from_conj w Hk.
  - unfold witness_called. apply existsb_exists. exists (c, cid, w).
    split.
    + cbn [facts_of_list f_accessor]. apply in_flat_map.
      exists (Fact_accessor c cid w). split; [ exact Hc | left; reflexivity ].
    + cbv beta iota. rewrite field_eqb_refl, node_eqb_refl. cbn [andb].
      apply mem_node_In. cbn [facts_of_list f_any_usage]. apply in_flat_map.
      exists (Fact_any_usage c).
      split; [ exact (wi_called a0 Hinv _ _ Hc) | left; reflexivity ].
Qed.
